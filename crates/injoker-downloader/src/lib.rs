//! Milestone 1: Rate-limited OpenDota discovery and zero-disk streaming bzip2
//! decompression from Valve replay CDNs directly into RAM.

pub mod config;
pub mod error;
pub mod events;
pub mod opendota;
pub mod stream;

pub use config::{DownloaderConfig, MatchQuery, MatchSource};
pub use error::DownloadError;
pub use events::{DownloadEvent, DownloadObserver, FnObserver, NoopObserver};
pub use opendota::OpenDotaClient;
pub use stream::{InMemoryReplay, ReplayDownloader, ReplayStreamReader, StreamOutcome};

pub(crate) fn ensure_tls_provider() {
    static INIT: std::sync::Once = std::sync::Once::new();
    INIT.call_once(|| {
        let _ = rustls_graviola::default_provider().install_default();
    });
}

#[cfg(test)]
mod tests {
    use std::io::{Read, Write};
    use std::sync::Arc;
    use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
    use std::time::Duration;

    use bzip2::Compression;
    use bzip2::write::BzEncoder;
    use bytes::Bytes;
    use injoker_core::{DEM_MAGIC, ReplayMeta, Team};
    use serde::Deserialize;
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::net::TcpListener;
    use tokio::sync::{Mutex, mpsc};

    use super::*;

    #[derive(Debug, Deserialize)]
    struct HeroWrap {
        #[serde(deserialize_with = "crate::opendota::deserialize_hero_list")]
        heroes: Vec<u16>,
    }

    fn bz2_compress(data: &[u8]) -> Vec<u8> {
        let mut enc = BzEncoder::new(Vec::new(), Compression::fast());
        enc.write_all(data).unwrap();
        enc.finish().unwrap()
    }

    #[test]
    fn hero_list_deserializes_from_array_and_csv_string() {
        let from_arr: HeroWrap = serde_json::from_str(r#"{"heroes":[74,14,1,2,3]}"#).unwrap();
        assert_eq!(from_arr.heroes, vec![74, 14, 1, 2, 3]);

        let from_csv: HeroWrap = serde_json::from_str(r#"{"heroes":"74, 14, 1, 2, 3"}"#).unwrap();
        assert_eq!(from_csv.heroes, vec![74, 14, 1, 2, 3]);

        let from_empty: HeroWrap = serde_json::from_str(r#"{"heroes":""}"#).unwrap();
        assert!(from_empty.heroes.is_empty());

        let from_null: HeroWrap = serde_json::from_str(r#"{"heroes":null}"#).unwrap();
        assert!(from_null.heroes.is_empty());
    }

    #[test]
    fn config_validation_and_replay_url_construction() {
        let mut cfg = DownloaderConfig::default();
        assert!(cfg.validate().is_ok());

        let downloader = ReplayDownloader::new(cfg.clone()).unwrap();
        let meta = ReplayMeta {
            match_id: 6056286110,
            cluster: 187,
            replay_salt: 1627987562,
        };
        assert_eq!(
            downloader.replay_url(&meta),
            "http://replay187.valve.net/570/6056286110_1627987562.dem.bz2"
        );

        cfg.replay_batch_size = 0;
        assert!(cfg.validate().is_err());
        cfg.replay_batch_size = 101;
        assert!(cfg.validate().is_err());
        cfg.replay_batch_size = 50;
        cfg.max_requests_per_minute = 0;
        assert!(cfg.validate().is_err());
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn channel_reader_and_multibz_full_decompression() {
        let mut raw = Vec::from(DEM_MAGIC.as_slice());
        raw.extend((0..128 * 1024).map(|i| (i % 251) as u8));
        let compressed = bz2_compress(&raw);

        let (tx, rx) = mpsc::channel(4);
        tokio::spawn(async move {
            for chunk in compressed.chunks(13) {
                tx.send(Ok(Bytes::copy_from_slice(chunk))).await.unwrap();
            }
        });

        let counter = Arc::new(AtomicU64::new(0));
        let exceeded = Arc::new(AtomicBool::new(false));
        let out = tokio::task::spawn_blocking(move || {
            let mut reader = ReplayStreamReader::new(42, rx, 10 * 1024 * 1024, counter, exceeded);
            let mut buf = Vec::new();
            reader.read_to_end(&mut buf).unwrap();
            (buf, reader.decompressed_bytes())
        })
        .await
        .unwrap();

        assert_eq!(out.0, raw);
        assert_eq!(out.1 as usize, raw.len());
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn multistream_bzip2_decodes_all_concatenated_members() {
        let part1 = b"PBDEMS2\0part_one_payload";
        let part2 = b"_part_two_payload_after_boundary";
        let mut combined_bz2 = bz2_compress(part1);
        combined_bz2.extend_from_slice(&bz2_compress(part2));

        let (tx, rx) = mpsc::channel(4);
        tokio::spawn(async move {
            tx.send(Ok(Bytes::from(combined_bz2))).await.unwrap();
        });

        let counter = Arc::new(AtomicU64::new(0));
        let exceeded = Arc::new(AtomicBool::new(false));
        let out = tokio::task::spawn_blocking(move || {
            let mut reader = ReplayStreamReader::new(99, rx, 1024 * 1024, counter, exceeded);
            let mut buf = Vec::new();
            reader.read_to_end(&mut buf).unwrap();
            buf
        })
        .await
        .unwrap();

        let mut expected = Vec::from(part1.as_slice());
        expected.extend_from_slice(part2.as_slice());
        assert_eq!(out, expected);
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn early_drop_closes_channel_and_enforces_size_limit() {
        let mut raw = Vec::from(DEM_MAGIC.as_slice());
        let mut state: u32 = 0x9E37_79B9;
        for _ in 0..(256 * 1024) {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            raw.push((state >> 24) as u8);
        }
        let compressed = bz2_compress(&raw);

        // 1) Early drop test
        let (tx, rx) = mpsc::channel(2);
        let compressed_clone = compressed.clone();
        let producer = tokio::spawn(async move {
            for chunk in compressed_clone.chunks(64) {
                if tx.send(Ok(Bytes::copy_from_slice(chunk))).await.is_err() {
                    return true;
                }
            }
            false
        });

        let counter = Arc::new(AtomicU64::new(0));
        let exceeded = Arc::new(AtomicBool::new(false));
        let magic = tokio::task::spawn_blocking(move || {
            let mut reader = ReplayStreamReader::new(7, rx, 1024 * 1024, counter, exceeded);
            let mut hdr = [0u8; 8];
            reader.read_exact(&mut hdr).unwrap();
            drop(reader);
            hdr
        })
        .await
        .unwrap();
        assert_eq!(&magic, DEM_MAGIC);
        assert!(producer.await.unwrap());

        // 2) Size limit enforcement test
        let (tx2, rx2) = mpsc::channel(4);
        tokio::spawn(async move {
            tx2.send(Ok(Bytes::from(compressed))).await.unwrap();
        });
        let counter2 = Arc::new(AtomicU64::new(0));
        let exceeded2 = Arc::new(AtomicBool::new(false));
        let exceeded_check = Arc::clone(&exceeded2);
        let res = tokio::task::spawn_blocking(move || {
            let mut reader = ReplayStreamReader::new(8, rx2, 1024, counter2, exceeded2);
            let mut out = Vec::new();
            reader.read_to_end(&mut out)
        })
        .await
        .unwrap();
        assert!(res.is_err());
        assert!(exceeded_check.load(Ordering::Relaxed));
    }

    struct MockResponse {
        status: u16,
        reason: &'static str,
        content_type: &'static str,
        extra_headers: Vec<(String, String)>,
        body: Vec<u8>,
    }

    impl MockResponse {
        fn json(body: impl Into<Vec<u8>>) -> Self {
            Self {
                status: 200,
                reason: "OK",
                content_type: "application/json",
                extra_headers: Vec::new(),
                body: body.into(),
            }
        }

        fn binary(body: Vec<u8>) -> Self {
            Self {
                status: 200,
                reason: "OK",
                content_type: "application/octet-stream",
                extra_headers: Vec::new(),
                body,
            }
        }
    }

    async fn spawn_mock_http<F>(handler: F) -> (String, Arc<Mutex<Vec<String>>>)
    where
        F: Fn(&str, usize) -> MockResponse + Send + Sync + 'static,
    {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let recorded = Arc::new(Mutex::new(Vec::new()));
        let recorded_clone = Arc::clone(&recorded);
        let handler = Arc::new(handler);
        let call_idx = Arc::new(AtomicUsize::new(0));

        tokio::spawn(async move {
            loop {
                let Ok((mut socket, _)) = listener.accept().await else {
                    break;
                };
                let recorded = Arc::clone(&recorded_clone);
                let handler = Arc::clone(&handler);
                let idx = call_idx.fetch_add(1, Ordering::SeqCst);

                tokio::spawn(async move {
                    let mut buf = Vec::with_capacity(1024);
                    let mut tmp = [0u8; 1024];
                    loop {
                        let Ok(n) = socket.read(&mut tmp).await else {
                            return;
                        };
                        if n == 0 {
                            break;
                        }
                        buf.extend_from_slice(&tmp[..n]);
                        if buf.windows(4).any(|w| w == b"\r\n\r\n") {
                            break;
                        }
                    }

                    let req_str = String::from_utf8_lossy(&buf);
                    let first_line = req_str.lines().next().unwrap_or("");
                    let path_query = first_line.split_whitespace().nth(1).unwrap_or("/").to_owned();
                    recorded.lock().await.push(path_query.clone());

                    let resp = handler(&path_query, idx);
                    let mut head = format!(
                        "HTTP/1.1 {} {}\r\nContent-Type: {}\r\nContent-Length: {}\r\nConnection: close\r\n",
                        resp.status,
                        resp.reason,
                        resp.content_type,
                        resp.body.len()
                    );
                    for (k, v) in resp.extra_headers {
                        head.push_str(&format!("{k}: {v}\r\n"));
                    }
                    head.push_str("\r\n");

                    let _ = socket.write_all(head.as_bytes()).await;
                    let _ = socket.write_all(&resp.body).await;
                    let _ = socket.shutdown().await;
                });
            }
        });

        (format!("http://{addr}"), recorded)
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn mock_opendota_discover_public_and_batch_replays_with_429_retry() {
        let now = 1_750_000_000i64;
        let fresh = now - 3_600;
        let stale = now - 9 * 86_400;
        let replays_attempt = Arc::new(AtomicUsize::new(0));
        let replays_attempt_clone = Arc::clone(&replays_attempt);

        let (base_url, requests) = spawn_mock_http(move |path_query, _| {
            if path_query.starts_with("/api/publicMatches") {
                if !path_query.contains("less_than_match_id") {
                    let body = format!(
                        r#"[
                            {{"match_id": 9003, "start_time": {fresh}, "duration": 1800, "avg_rank_tier": 82.0, "cluster": 187, "radiant_team": [74, 1, 2, 3, 4], "dire_team": [5, 6, 7, 8, 9]}},
                            {{"match_id": 9002, "start_time": {fresh}, "duration": 400, "avg_rank_tier": 81.0, "cluster": 187, "radiant_team": [74, 1, 2, 3, 4], "dire_team": [5, 6, 7, 8, 9]}},
                            {{"match_id": 9001, "start_time": {fresh}, "duration": 1900, "avg_rank_tier": 85.0, "cluster": 188, "radiant_team": [10, 11, 12, 13, 14], "dire_team": [15, 16, 17, 18, 19]}}
                        ]"#
                    );
                    MockResponse::json(body)
                } else {
                    let body = format!(
                        r#"[
                            {{"match_id": 8999, "start_time": {fresh}, "duration": 2100, "avg_rank_tier": 80.5, "cluster": 152, "radiant_team": "1,2,3,4,5", "dire_team": "6,7,8,9,74"}},
                            {{"match_id": 8990, "start_time": {stale}, "duration": 2200, "avg_rank_tier": 80.0, "cluster": 152, "radiant_team": [74, 1, 2, 3, 4], "dire_team": [5, 6, 7, 8, 9]}}
                        ]"#
                    );
                    MockResponse::json(body)
                }
            } else if path_query.starts_with("/api/replays") {
                let attempt = replays_attempt_clone.fetch_add(1, Ordering::SeqCst);
                if attempt == 1 {
                    return MockResponse {
                        status: 429,
                        reason: "Too Many Requests",
                        content_type: "application/json",
                        extra_headers: vec![("Retry-After".to_owned(), "0".to_owned())],
                        body: b"{}".to_vec(),
                    };
                }
                let query = path_query.split_once('?').map(|x| x.1).unwrap_or("");
                let items: Vec<String> = query
                    .split('&')
                    .filter_map(|kv| kv.strip_prefix("match_id="))
                    .map(|id| format!(r#"{{"match_id":{id},"cluster":187,"replay_salt":123456}}"#))
                    .collect();
                MockResponse::json(format!("[{}]", items.join(",")))
            } else {
                MockResponse {
                    status: 404,
                    reason: "Not Found",
                    content_type: "text/plain",
                    extra_headers: Vec::new(),
                    body: Vec::new(),
                }
            }
        })
        .await;

        let cfg = DownloaderConfig {
            opendota_base_url: format!("{base_url}/api"),
            max_requests_per_minute: 600,
            rate_limit_burst: 20,
            replay_batch_size: 50,
            max_retries: 2,
            ..DownloaderConfig::default()
        };

        let client = OpenDotaClient::new(cfg).unwrap();
        let query = MatchQuery {
            source: MatchSource::PublicMatches {
                min_rank: 80,
                max_pages: 5,
            },
            hero_id: 74,
            max_age_days: 7,
            min_duration_secs: 600,
            target_matches: 10,
        };
        let matches = client.discover_matches_at(&query, now).await.unwrap();
        assert_eq!(matches.len(), 2);
        assert_eq!(matches[0].match_id, 9003);
        assert_eq!(matches[0].invoker_team, Team::Radiant);
        assert_eq!(matches[1].match_id, 8999);
        assert_eq!(matches[1].invoker_team, Team::Dire);

        // Batch 125 IDs -> 3 batches (50, 50, 25); 2nd call hits 429 and retries -> 4 HTTP requests
        let ids: Vec<u64> = (1..=125).collect();
        let metas = client.fetch_replay_metadata(&ids).await.unwrap();
        assert_eq!(metas.len(), 125);

        let recorded = requests.lock().await;
        let replay_reqs: Vec<&String> = recorded
            .iter()
            .filter(|r| r.starts_with("/api/replays"))
            .collect();
        assert_eq!(replay_reqs.len(), 4);
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn mock_opendota_discover_pro_explorer() {
        let now = 1_750_000_000i64;
        let fresh = now - 7_200;

        let (base_url, recorded) = spawn_mock_http(move |path_query, _| {
            if path_query.starts_with("/api/explorer") {
                let body = format!(
                    r#"{{
                        "rows": [
                            {{"match_id": "7712345678", "start_time": {fresh}, "duration": 2400, "cluster": 227, "replay_salt": "99887766", "player_slot": 130}},
                            {{"match_id": 7712345679, "start_time": {fresh}, "duration": 2000, "cluster": 227, "replay_salt": 11223344, "player_slot": 2}}
                        ]
                    }}"#
                );
                MockResponse::json(body)
            } else {
                MockResponse {
                    status: 404,
                    reason: "Not Found",
                    content_type: "text/plain",
                    extra_headers: Vec::new(),
                    body: Vec::new(),
                }
            }
        })
        .await;

        let cfg = DownloaderConfig {
            opendota_base_url: format!("{base_url}/api"),
            max_requests_per_minute: 600,
            rate_limit_burst: 10,
            ..DownloaderConfig::default()
        };
        let client = OpenDotaClient::new(cfg).unwrap();
        let query = MatchQuery {
            source: MatchSource::ProExplorer {
                limit: 25,
                mid_only: true,
            },
            hero_id: 74,
            max_age_days: 7,
            min_duration_secs: 600,
            target_matches: 25,
        };
        let matches = client.discover_matches_at(&query, now).await.unwrap();
        assert_eq!(matches.len(), 2);
        assert_eq!(matches[0].match_id, 7712345678);
        assert_eq!(matches[0].invoker_team, Team::Dire);
        assert_eq!(matches[0].replay_salt, Some(99887766));
        assert_eq!(matches[1].invoker_team, Team::Radiant);
        let reqs = recorded.lock().await;
        assert!(reqs.iter().any(|r| r.contains("lane_role")));
    }

    fn zstd_raw_frame(payload: &[u8]) -> Vec<u8> {
        let mut out = Vec::new();
        // Magic number: 0xFD2FB528 little-endian
        out.extend_from_slice(&[0x28, 0xB5, 0x2F, 0xFD]);
        // Frame_Header_Descriptor: Single_Segment_Flag = 1 (0x20), FCS_Flag = 0 -> 1-byte FCS
        out.push(0x20);
        let len_u8 = u8::try_from(payload.len()).expect("raw test frame payload <= 255 bytes");
        out.push(len_u8);
        // Block_Header: Last_Block = 1, Block_Type = 0 (Raw), Block_Size = len
        let hdr = 1u32 | ((payload.len() as u32) << 3);
        let hdr_le = hdr.to_le_bytes();
        out.extend_from_slice(&hdr_le[..3]);
        out.extend_from_slice(payload);
        out
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn auto_decompress_zstd_single_and_multiframe() {
        let part1 = b"PBDEMS2\0zstd_first_frame_payload";
        let part2 = b"_zstd_second_concatenated_frame";
        let mut combined_zst = zstd_raw_frame(part1);
        combined_zst.extend_from_slice(&zstd_raw_frame(part2));

        let (tx, rx) = mpsc::channel(4);
        tokio::spawn(async move {
            for chunk in combined_zst.chunks(5) {
                tx.send(Ok(Bytes::copy_from_slice(chunk))).await.unwrap();
            }
        });

        let counter = Arc::new(AtomicU64::new(0));
        let exceeded = Arc::new(AtomicBool::new(false));
        let (out, counted) = tokio::task::spawn_blocking(move || {
            let mut reader = ReplayStreamReader::new(77, rx, 1024 * 1024, counter, exceeded);
            let mut buf = Vec::new();
            reader.read_to_end(&mut buf).unwrap();
            let c = reader.decompressed_bytes();
            (buf, c)
        })
        .await
        .unwrap();

        let mut expected = Vec::from(part1.as_slice());
        expected.extend_from_slice(part2.as_slice());
        assert_eq!(out, expected);
        assert_eq!(counted as usize, expected.len());
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn opendota_replays_404_falls_back_to_explorer_and_matches_and_caches_flag() {
        let (base_url, recorded) = spawn_mock_http(move |path_query, _| {
            if path_query.starts_with("/api/explorer") {
                if path_query.contains("9121486681") {
                    MockResponse::json(
                        r#"{"rows":[{"match_id":9121486681,"cluster":444,"replay_salt":102227554}]}"#,
                    )
                } else {
                    MockResponse::json(r#"{"rows":[]}"#)
                }
            } else if path_query == "/api/matches/9123586091" {
                MockResponse::json(
                    r#"{"match_id":9123586091,"cluster":436,"replay_salt":1844750123}"#,
                )
            } else if path_query == "/api/matches/9000000001" {
                MockResponse::json(r#"{"match_id":9000000001,"cluster":227,"replay_salt":777}"#)
            } else {
                MockResponse {
                    status: 404,
                    reason: "Not Found",
                    content_type: "application/json",
                    extra_headers: Vec::new(),
                    body: br#"{"error":"Not Found"}"#.to_vec(),
                }
            }
        })
        .await;

        let cfg = DownloaderConfig {
            opendota_base_url: format!("{base_url}/api"),
            max_requests_per_minute: 600,
            rate_limit_burst: 20,
            replay_batch_size: 50,
            ..DownloaderConfig::default()
        };
        let client = OpenDotaClient::new(cfg).unwrap();

        let metas1 = client
            .fetch_replay_metadata(&[9121486681, 9123586091, 9999999999])
            .await
            .unwrap();
        assert_eq!(metas1.len(), 2);
        assert_eq!(metas1[0].match_id, 9121486681);
        assert_eq!(metas1[0].cluster, 444);
        assert_eq!(metas1[1].match_id, 9123586091);
        assert_eq!(metas1[1].replay_salt, 1844750123);

        // Second call must skip `/api/replays` because 404 was cached.
        let metas2 = client.fetch_replay_metadata(&[9000000001]).await.unwrap();
        assert_eq!(metas2.len(), 1);
        assert_eq!(metas2[0].replay_salt, 777);

        let reqs = recorded.lock().await;
        let replays_calls = reqs
            .iter()
            .filter(|r| r.starts_with("/api/replays"))
            .count();
        assert_eq!(replays_calls, 1);

        // Batch of 3 invokes `/api/explorer` once; single-ID lookup skips `/api/explorer`.
        let explorer_calls = reqs
            .iter()
            .filter(|r| r.starts_with("/api/explorer"))
            .count();
        assert_eq!(explorer_calls, 1);

        assert_eq!(crate::opendota::rate_limit_backoff(0), Duration::from_secs(15));
        assert_eq!(crate::opendota::rate_limit_backoff(1), Duration::from_secs(30));
        assert_eq!(crate::opendota::rate_limit_backoff(2), Duration::from_secs(45));
        assert_eq!(crate::opendota::rate_limit_backoff(3), Duration::from_secs(60));
        assert_eq!(crate::opendota::rate_limit_backoff(4), Duration::from_secs(60));
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn mock_valve_cdn_stream_full_early_abort_and_404() {
        let mut payload = Vec::from(DEM_MAGIC.as_slice());
        payload.extend((0..256 * 1024).map(|i| (i % 199) as u8));
        let bz2_payload = bz2_compress(&payload);

        let (base_url, _) = spawn_mock_http(move |path_query, _| {
            if path_query == "/cluster/187/570/1001_555.dem.bz2" {
                MockResponse::binary(bz2_payload.clone())
            } else {
                MockResponse {
                    status: 404,
                    reason: "Not Found",
                    content_type: "text/plain",
                    extra_headers: Vec::new(),
                    body: b"not found".to_vec(),
                }
            }
        })
        .await;

        let cfg = DownloaderConfig {
            valve_cdn_template: format!(
                "{base_url}/cluster/{{cluster}}/570/{{match_id}}_{{replay_salt}}.dem.bz2"
            ),
            download_timeout: Duration::from_secs(10),
            ..DownloaderConfig::default()
        };
        let downloader = ReplayDownloader::new(cfg.clone()).unwrap();

        let ok_meta = ReplayMeta {
            match_id: 1001,
            cluster: 187,
            replay_salt: 555,
        };

        // 1) Full download to memory
        let in_mem = downloader.download_to_memory(&ok_meta).await.unwrap();
        assert_eq!(in_mem.bytes, payload);

        // 2) Early abort after reading DEM_MAGIC header
        let early = downloader
            .stream_and_process(&ok_meta, |reader| -> Result<[u8; 8], std::io::Error> {
                let mut hdr = [0u8; 8];
                reader.read_exact(&mut hdr)?;
                Ok(hdr)
            })
            .await
            .unwrap();
        assert_eq!(&early.value, DEM_MAGIC);

        // 3) Missing replay -> ReplayNotFound
        let missing_meta = ReplayMeta {
            match_id: 9999,
            cluster: 187,
            replay_salt: 404,
        };
        let err = downloader.download_to_memory(&missing_meta).await.unwrap_err();
        assert!(matches!(err, DownloadError::ReplayNotFound { match_id: 9999, .. }));

        // 4) Size cap exceeded -> DecompressedSizeExceeded
        let capped_cfg = DownloaderConfig {
            max_decompressed_bytes: 1024,
            ..cfg
        };
        let capped_dl = ReplayDownloader::new(capped_cfg).unwrap();
        let cap_err = capped_dl.download_to_memory(&ok_meta).await.unwrap_err();
        assert!(matches!(
            cap_err,
            DownloadError::DecompressedSizeExceeded { match_id: 1001, limit_bytes: 1024 }
        ));
    }
}
