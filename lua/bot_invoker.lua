-- Live Dota 2 Bot Scripting bridge for the Injoker Decision Transformer (`injoker-serve`).
-- Install into `game/dota/scripts/vscripts/bots/bot_invoker.lua` via `scripts/install_dota_bot.sh`.

local SERVER_HOST_PORT = ":8765"
local SERVER_HTTP_BASE = "http://127.0.0.1:8765"
local TICK_INTERVAL = 0.15
local HTTP_TIMEOUT = 2.0
local INTERACTION_RADIUS = 2500.0
local COURIER_CHECK_INTERVAL = 3.0

local json = nil
do
    local ok, mod = pcall(require, GetScriptDirectory() .. "/ts_libs/utils/json")
    if ok and mod and mod.encode and mod.decode then
        json = mod
    else
        local ok2, mod2 = pcall(require, "game/dkjson")
        if ok2 and mod2 and mod2.encode and mod2.decode then
            json = mod2
        end
    end
end

local SPELL_NAMES = {
    "invoker_cold_snap",
    "invoker_ghost_walk",
    "invoker_ice_wall",
    "invoker_emp",
    "invoker_tornado",
    "invoker_alacrity",
    "invoker_sun_strike",
    "invoker_forge_spirit",
    "invoker_chaos_meteor",
    "invoker_deafening_blast",
}

local ORB_NAMES = {
    "invoker_quas",
    "invoker_wex",
    "invoker_exort",
}

local last_sent_time = -999.0
local inflight = false
local inflight_since = -999.0
local last_dota_time = nil
local last_courier_check = -999.0
local enemy_fog_cache = {}
local orb_ring = {}
local orb_sync_init = false
local live_units = {}
local error_logged = false
local transport_logged = false
local start_logged = false
local req_nil_logged = false
local resp_logged = false
local http_err_logged = false
local pending_actions = nil
local first_exec_logged = false
-- Last move/attack-move order, re-queued after orb/Invoke-only phrases (see execute_actions).
local last_resume = nil
local resume_missing_logged = false

local function reset_local_state()
    enemy_fog_cache = {}
    orb_ring = {}
    orb_sync_init = false
    live_units = {}
    pending_actions = nil
    last_courier_check = -999.0
    last_resume = nil
end

local function make_post_request(path)
    if type(CreateHTTPRequest) == "function" then
        local ok, req = pcall(CreateHTTPRequest, SERVER_HOST_PORT .. path)
        if ok and req then
            if not transport_logged then
                print("[INJOKER_BOT] Connected via CreateHTTPRequest('" .. SERVER_HOST_PORT .. path .. "')")
                transport_logged = true
            end
            return req
        end
    end
    if type(CreateRemoteHTTPRequest) == "function" then
        local ok, req = pcall(CreateRemoteHTTPRequest, SERVER_HTTP_BASE .. path)
        if ok and req then
            if not transport_logged then
                print("[INJOKER_BOT] Connected via CreateRemoteHTTPRequest('" .. SERVER_HTTP_BASE .. path .. "')")
                transport_logged = true
            end
            return req
        end
    end
    if type(CreateHTTPRequest) == "function" then
        local ok, req = pcall(CreateHTTPRequest, "POST", SERVER_HTTP_BASE .. path)
        if ok and req then
            if not transport_logged then
                print("[INJOKER_BOT] Connected via CreateHTTPRequest('POST', '" .. SERVER_HTTP_BASE .. path .. "')")
                transport_logged = true
            end
            return req
        end
    end
    return nil
end

local function safe_call(fn, default_val)
    local ok, res = pcall(fn)
    if ok and res ~= nil then
        return res
    end
    return default_val
end

local function read_status_flags(u)
    if u == nil then return 0 end
    local bits = 0
    if safe_call(function() return u:IsStunned() end, false) then bits = bits + 1 end
    if safe_call(function() return u:IsSilenced() end, false) then bits = bits + 2 end
    if safe_call(function() return u:IsHexed() end, false) then bits = bits + 4 end
    if safe_call(function() return u:IsRooted() end, false) then bits = bits + 8 end
    if safe_call(function() return u:IsInvisible() end, false) then bits = bits + 16 end
    if safe_call(function() return u:IsMagicImmune() end, false) then bits = bits + 32 end
    if safe_call(function() return u:IsDisarmed() end, false) then bits = bits + 64 end
    if safe_call(function() return u:IsInvulnerable() end, false) then bits = bits + 128 end
    if safe_call(function() return u:IsMuted() end, false) then bits = bits + 256 end
    if safe_call(function() return u:IsChanneling() end, false) then bits = bits + 512 end
    return bits
end

local function push_orb_ring(orb_idx)
    table.insert(orb_ring, orb_idx)
    while #orb_ring > 3 do
        table.remove(orb_ring, 1)
    end
end

local function sync_orbs(bot)
    local counts = { [0] = 0, [1] = 0, [2] = 0 }
    local num_mods = safe_call(function() return bot:NumModifiers() end, 0)
    for i = 0, num_mods - 1 do
        local mname = safe_call(function() return bot:GetModifierName(i) end, "")
        if mname == "modifier_invoker_quas_instance" then
            counts[0] = counts[0] + 1
        elseif mname == "modifier_invoker_wex_instance" then
            counts[1] = counts[1] + 1
        elseif mname == "modifier_invoker_exort_instance" then
            counts[2] = counts[2] + 1
        end
    end

    local ring_counts = { [0] = 0, [1] = 0, [2] = 0 }
    for _, o in ipairs(orb_ring) do
        ring_counts[o] = (ring_counts[o] or 0) + 1
    end

    if (not orb_sync_init)
        or ring_counts[0] ~= counts[0]
        or ring_counts[1] ~= counts[1]
        or ring_counts[2] ~= counts[2]
    then
        orb_ring = {}
        for oid = 0, 2 do
            for _ = 1, counts[oid] do
                push_orb_ring(oid)
            end
        end
        orb_sync_init = true
    end
    return orb_ring
end

local function map_rune_type(rt)
    if rt == RUNE_DOUBLEDAMAGE then return 0 end
    if rt == RUNE_HASTE then return 1 end
    if rt == RUNE_ILLUSION then return 2 end
    if rt == RUNE_INVISIBILITY then return 3 end
    if rt == RUNE_REGENERATION then return 4 end
    if rt == RUNE_BOUNTY then return 5 end
    if rt == RUNE_ARCANE then return 6 end
    if rt == RUNE_WATER then return 7 end
    if RUNE_SHIELD and rt == RUNE_SHIELD then return 8 end
    if RUNE_WISDOM and rt == RUNE_WISDOM then return 9 end
    return 10
end

local function classify_creep_kind(name, unit)
    if string.find(name, "forged_spirit") then return 4 end
    if string.find(name, "siege") then return 3 end
    if string.find(name, "flagbearer") then return 2 end
    if string.find(name, "ranged") then return 1 end
    if string.find(name, "melee") then return 0 end
    local atk_range = safe_call(function() return unit:GetAttackRange() end, 150)
    if atk_range > 260 then return 1 end
    return 0
end

local function is_unit_attacking(u)
    if u == nil then return false end
    if type(u.IsAttacking) == "function" then
        local ok, res = pcall(u.IsAttacking, u)
        if ok and res ~= nil then return res end
    end
    if type(u.GetCurrentActionType) == "function" and BOT_ACTION_TYPE_ATTACK ~= nil then
        local ok, act = pcall(u.GetCurrentActionType, u)
        if ok and act == BOT_ACTION_TYPE_ATTACK then return true end
    end
    return safe_call(function() return u:GetAttackTarget() ~= nil end, false)
end

local function classify_building(b)
    if b == nil then return nil, 0 end
    local bname = safe_call(function() return b:GetUnitName() end, "")
    if safe_call(function() return b:IsTower() end, false) or string.find(bname, "tower") then
        local tstr = string.match(bname, "tower(%d)")
        return 0, (tstr and tonumber(tstr) or 1)
    end
    if string.find(bname, "rax") or string.find(bname, "barracks") then
        return (string.find(bname, "range") and 2 or 1), 0
    end
    if string.find(bname, "fort")
        or b == GetAncient(TEAM_RADIANT)
        or b == GetAncient(TEAM_DIRE)
    then
        return 3, 0
    end
    return nil, 0
end

local function read_public_items(hero)
    local out = {}
    for s = 0, 5 do
        local it = safe_call(function() return hero:GetItemInSlot(s) end, nil)
        if it ~= nil then
            table.insert(out, {
                slot = s,
                name = safe_call(function() return it:GetName() end, ""),
            })
        end
    end
    return out
end

local function find_unit_courier(bot)
    local pid = bot:GetPlayerID()
    local max_c = safe_call(function()
        if type(GetNumCouriers) == "function" then return GetNumCouriers() end
        return 5
    end, 5)
    for i = 0, max_c - 1 do
        local c = safe_call(function() return GetCourier(i) end, nil)
        if c ~= nil and safe_call(function() return c:GetPlayerID() end, -1) == pid then
            return c
        end
    end
    return nil
end

local function maybe_use_courier(bot, now)
    if now - last_courier_check < COURIER_CHECK_INTERVAL then return end
    last_courier_check = now
    if not bot:IsAlive() then return end

    local stash_val = safe_call(function() return bot:GetStashValue() end, 0)
    local courier_val = safe_call(function() return bot:GetCourierValue() end, 0)
    if stash_val <= 0 and courier_val <= 0 then return end

    local courier = find_unit_courier(bot)
    if courier == nil then return end
    local cstate = safe_call(function() return GetCourierState(courier) end, -1)
    if cstate == COURIER_STATE_DEAD or cstate == COURIER_STATE_DELIVERING_ITEMS then
        return
    end
    if cstate == COURIER_STATE_AT_BASE then
        if COURIER_ACTION_TAKE_AND_TRANSFER_ITEMS ~= nil then
            bot:ActionImmediate_Courier(courier, COURIER_ACTION_TAKE_AND_TRANSFER_ITEMS)
        else
            if stash_val > 0 and COURIER_ACTION_TAKE_STASH_ITEMS ~= nil then
                bot:ActionImmediate_Courier(courier, COURIER_ACTION_TAKE_STASH_ITEMS)
            end
            if COURIER_ACTION_TRANSFER_ITEMS ~= nil then
                bot:ActionImmediate_Courier(courier, COURIER_ACTION_TRANSFER_ITEMS)
            end
        end
    elseif courier_val > 0 and cstate == COURIER_STATE_IDLE and COURIER_ACTION_TRANSFER_ITEMS ~= nil then
        bot:ActionImmediate_Courier(courier, COURIER_ACTION_TRANSFER_ITEMS)
    end
end

local function collect_observation(bot)
    local tick_units = {}
    local unit_to_uid = {}
    local next_dyn_uid = 100

    local function register_hero(u, pid)
        if u == nil then return -1 end
        if unit_to_uid[u] ~= nil then return unit_to_uid[u] end
        local uid = (pid ~= nil and pid >= 0) and (10 + pid) or next_dyn_uid
        if uid >= next_dyn_uid then next_dyn_uid = uid + 1 end
        unit_to_uid[u] = uid
        tick_units[uid] = u
        return uid
    end

    local function register_unit(u)
        if u == nil then return -1 end
        if unit_to_uid[u] ~= nil then return unit_to_uid[u] end
        local uid = next_dyn_uid
        next_dyn_uid = next_dyn_uid + 1
        unit_to_uid[u] = uid
        tick_units[uid] = u
        return uid
    end

    local dota_t = DotaTime()
    local is_day = safe_call(function()
        local tod = GetTimeOfDay()
        return tod >= 0.25 and tod < 0.75
    end, (dota_t >= 0 and (dota_t % 600) < 300))

    local my_team = GetTeam()
    local team_id = (my_team == TEAM_DIRE) and 1 or 0
    local glyph_cd = safe_call(function() return GetGlyphCooldown() end, 0.0)
    local rk = safe_call(function() return GetRoshanKillTime() end, 0.0)
    local roshan_died = -1.0
    if rk ~= nil and rk > 0 and dota_t >= rk and (dota_t - rk) <= 660.0 then
        roshan_died = dota_t - rk
    end

    local my_pid = bot:GetPlayerID()
    local inv_uid = register_hero(bot, my_pid)
    local inv_loc = bot:GetLocation()

    local orb_levels = {}
    local upgradable = {}
    for _, oname in ipairs(ORB_NAMES) do
        local ab = bot:GetAbilityByName(oname)
        local lvl = ab and ab:GetLevel() or 0
        table.insert(orb_levels, lvl)
        if ab and safe_call(function() return ab:CanAbilityBeUpgraded() end, false) then
            table.insert(upgradable, oname)
        end
    end

    local invoke_ab = bot:GetAbilityByName("invoker_invoke")
    local invoke_cd = invoke_ab and math.max(0.0, invoke_ab:GetCooldownTimeRemaining()) or 0.0
    local invoke_ready = invoke_ab ~= nil and safe_call(function() return invoke_ab:IsFullyCastable() end, false)
    if invoke_ab and safe_call(function() return invoke_ab:CanAbilityBeUpgraded() end, false) then
        table.insert(upgradable, "invoker_invoke")
    end

    local invoked_slots = {}
    for _, s in ipairs({ 3, 4 }) do
        local sab = safe_call(function() return bot:GetAbilityInSlot(s) end, nil)
        local sname = sab and sab:GetName() or ""
        if sname ~= "" and sname ~= "invoker_empty1" and sname ~= "invoker_empty2" then
            table.insert(invoked_slots, sname)
        else
            table.insert(invoked_slots, "")
        end
    end

    local spell_cds = {}
    local ready_spells = {}
    for _, sname in ipairs(SPELL_NAMES) do
        local ab = bot:GetAbilityByName(sname)
        if ab ~= nil then
            local cd = math.max(0.0, safe_call(function() return ab:GetCooldownTimeRemaining() end, 0.0))
            spell_cds[sname] = cd
            local hidden = safe_call(function() return ab:IsHidden() end, true)
            if not hidden and safe_call(function() return ab:IsFullyCastable() end, false) then
                table.insert(ready_spells, sname)
            end
        else
            spell_cds[sname] = 0.0
        end
    end

    -- Scan talent slots (indices 0..25)
    for slot_i = 0, 25 do
        local tab = safe_call(function() return bot:GetAbilityInSlot(slot_i) end, nil)
        if tab ~= nil
            and safe_call(function() return tab:IsTalent() end, false)
            and safe_call(function() return tab:CanAbilityBeUpgraded() end, false)
        then
            table.insert(upgradable, tab:GetName())
        end
    end

    local active_orbs = sync_orbs(bot)
    local orb_strs = {}
    for _, o in ipairs(active_orbs) do
        if o == 0 then table.insert(orb_strs, "Q")
        elseif o == 1 then table.insert(orb_strs, "W")
        elseif o == 2 then table.insert(orb_strs, "E")
        end
    end

    -- Invoker items (0..8 + 15 TP + 16 Neutral)
    local inv_items = {}
    local aegis_holder_uid = -1
    local check_slots = { 0, 1, 2, 3, 4, 5, 6, 7, 8, 15, 16 }
    for _, s in ipairs(check_slots) do
        local it = safe_call(function() return bot:GetItemInSlot(s) end, nil)
        if it ~= nil then
            local iname = safe_call(function() return it:GetName() end, "")
            if iname == "item_aegis" then
                aegis_holder_uid = inv_uid
            end
            table.insert(inv_items, {
                slot = s,
                name = iname,
                cooldown = math.max(0.0, safe_call(function() return it:GetCooldownTimeRemaining() end, 0.0)),
                charges = safe_call(function() return it:GetCurrentCharges() end, 0),
                is_ready = safe_call(function() return it:IsFullyCastable() end, false),
                mana_cost = safe_call(function() return it:GetManaCost() end, 0),
            })
        end
    end

    -- Courier snapshot
    local courier_tbl = { present = false }
    local courier = find_unit_courier(bot)
    if courier ~= nil then
        local cloc = safe_call(function() return courier:GetLocation() end, inv_loc)
        local cstate = safe_call(function() return GetCourierState(courier) end, -1)
        local cdeliv = 0
        if cstate == COURIER_STATE_DELIVERING_ITEMS then
            cdeliv = 2
        elseif safe_call(function() return bot:GetCourierValue() end, 0) > 0 then
            cdeliv = 1
        end
        courier_tbl = {
            present = true,
            x = cloc.x,
            y = cloc.y,
            z = cloc.z,
            is_alive = (cstate ~= COURIER_STATE_DEAD),
            delivery_state = cdeliv,
        }
    end

    local invoker_tbl = {
        uid = inv_uid,
        x = inv_loc.x,
        y = inv_loc.y,
        z = inv_loc.z,
        facing_deg = safe_call(function() return bot:GetFacing() end, 0.0),
        hp = bot:GetHealth(),
        max_hp = math.max(1, bot:GetMaxHealth()),
        mana = bot:GetMana(),
        max_mana = math.max(1, bot:GetMaxMana()),
        attack_speed = safe_call(function() return bot:GetAttackSpeed() end, 100.0),
        attack_damage = safe_call(function() return bot:GetAttackDamage() end, 50),
        armor = safe_call(function() return bot:GetArmor() end, 0.0),
        move_speed = safe_call(function() return bot:GetCurrentMovementSpeed() end, 300),
        level = bot:GetLevel(),
        xp = safe_call(function() return bot:GetCurrentXP() end, 0),
        gold = bot:GetGold(),
        net_worth = safe_call(function() return bot:GetNetWorth() end, bot:GetGold()),
        last_hits = safe_call(function() return bot:GetLastHits() end, 0),
        denies = safe_call(function() return bot:GetDenies() end, 0),
        kills = safe_call(function() return GetHeroKills(my_pid) end, 0),
        deaths = safe_call(function() return GetHeroDeaths(my_pid) end, 0),
        assists = safe_call(function() return GetHeroAssists(my_pid) end, 0),
        is_alive = bot:IsAlive(),
        -- Replays record 0 while alive; GetRespawnTime() returns the next respawn duration even when alive.
        respawn_time_sec = bot:IsAlive() and 0.0
            or math.max(0.0, safe_call(function() return bot:GetRespawnTime() end, 0.0)),
        is_attacking = is_unit_attacking(bot),
        status_flags = read_status_flags(bot),
        orb_levels = orb_levels,
        active_orbs = orb_strs,
        invoked_slots = invoked_slots,
        invoke_cooldown = invoke_cd,
        invoke_ready = invoke_ready,
        spell_cooldowns = spell_cds,
        ready_spells = ready_spells,
        ability_points = safe_call(function() return bot:GetAbilityPoints() end, 0),
        upgradable = upgradable,
        items = inv_items,
    }

    -- Allies
    local allies_tbl = {}
    for _, h in pairs(GetUnitList(UNIT_LIST_ALLIED_HEROES) or {}) do
        if h ~= nil and h ~= bot and not safe_call(function() return h:IsIllusion() end, false) then
            local apid = safe_call(function() return h:GetPlayerID() end, -1)
            local auid = register_hero(h, apid)
            local aloc = h:GetLocation()
            local tp_ab = safe_call(function() return h:GetItemInSlot(15) end, nil)
            local tp_cd = tp_ab and math.max(0.0, tp_ab:GetCooldownTimeRemaining()) or 0.0
            local ult_ab = safe_call(function() return h:GetAbilityInSlot(5) end, nil)
            local ult_cd = ult_ab and math.max(0.0, ult_ab:GetCooldownTimeRemaining()) or 0.0
            if aegis_holder_uid < 0 and safe_call(function() return h:FindItemSlot("item_aegis") >= 0 end, false) then
                aegis_holder_uid = auid
            end
            table.insert(allies_tbl, {
                uid = auid,
                hero_name = safe_call(function() return h:GetUnitName() end, ""),
                x = aloc.x,
                y = aloc.y,
                z = aloc.z,
                facing_deg = safe_call(function() return h:GetFacing() end, 0.0),
                hp = h:GetHealth(),
                max_hp = math.max(1, h:GetMaxHealth()),
                mana = h:GetMana(),
                max_mana = math.max(1, h:GetMaxMana()),
                level = h:GetLevel(),
                is_alive = h:IsAlive(),
                ult_cooldown = ult_cd,
                tp_cooldown = tp_cd,
                status_flags = read_status_flags(h),
                items = read_public_items(h),
            })
        end
    end

    -- Enemies (strictly public: visible hero units + GetHeroLastSeenInfo fog cache)
    local visible_enemies_by_pid = {}
    for _, h in pairs(GetUnitList(UNIT_LIST_ENEMY_HEROES) or {}) do
        if h ~= nil and not safe_call(function() return h:IsIllusion() end, false) then
            local epid = safe_call(function() return h:GetPlayerID() end, -1)
            if epid >= 0 then
                visible_enemies_by_pid[epid] = h
            end
        end
    end

    local enemies_tbl = {}
    for _, epid in ipairs(GetTeamPlayers(GetOpposingTeam()) or {}) do
        local vis_h = visible_enemies_by_pid[epid]
        if vis_h ~= nil then
            local euid = register_hero(vis_h, epid)
            local eloc = vis_h:GetLocation()
            local e_alive = vis_h:IsAlive()
            if aegis_holder_uid < 0 and safe_call(function() return vis_h:FindItemSlot("item_aegis") >= 0 end, false) then
                aegis_holder_uid = euid
            end
            local snap = {
                uid = euid,
                hero_name = safe_call(function() return vis_h:GetUnitName() end, ""),
                visible = true,
                fog_s = 0.0,
                x = eloc.x,
                y = eloc.y,
                z = eloc.z,
                facing_deg = safe_call(function() return vis_h:GetFacing() end, 0.0),
                hp = vis_h:GetHealth(),
                max_hp = math.max(1, vis_h:GetMaxHealth()),
                mana = vis_h:GetMana(),
                max_mana = math.max(1, vis_h:GetMaxMana()),
                attack_damage = safe_call(function() return vis_h:GetAttackDamage() end, 50),
                move_speed = safe_call(function() return vis_h:GetCurrentMovementSpeed() end, 300),
                level = vis_h:GetLevel(),
                is_alive = e_alive,
                armor = safe_call(function() return vis_h:GetArmor() end, 0.0),
                is_attacking = is_unit_attacking(vis_h),
                status_flags = read_status_flags(vis_h),
                items = read_public_items(vis_h),
            }
            enemy_fog_cache[epid] = snap
            table.insert(enemies_tbl, snap)
        else
            local cached = enemy_fog_cache[epid]
            local lsi = safe_call(function() return GetHeroLastSeenInfo(epid) end, nil)
            local has_lsi = (lsi ~= nil
                and lsi[1] ~= nil
                and lsi[1].location ~= nil
                and (lsi[1].location.x ~= 0 or lsi[1].location.y ~= 0)
                and (lsi[1].time_since_seen or 999.0) < 300.0)
            if cached ~= nil or has_lsi then
                local lx, ly, lz, fog_s = 0.0, 0.0, 0.0, 600.0
                if has_lsi then
                    lx = lsi[1].location.x
                    ly = lsi[1].location.y
                    lz = lsi[1].location.z
                    fog_s = lsi[1].time_since_seen or 600.0
                elseif cached ~= nil then
                    lx, ly, lz = cached.x, cached.y, cached.z
                    fog_s = (cached.fog_s or 0.0) + TICK_INTERVAL
                end
                local e_alive = safe_call(function() return IsHeroAlive(epid) end, true)
                local e_lvl = safe_call(function() return GetHeroLevel(epid) end, cached and cached.level or 1)
                local hname = (cached and cached.hero_name) or safe_call(function() return GetSelectedHeroName(epid) end, "")
                local snap = {
                    uid = 10 + epid,
                    hero_name = hname,
                    visible = false,
                    fog_s = fog_s,
                    x = lx,
                    y = ly,
                    z = lz,
                    facing_deg = cached and cached.facing_deg or 0.0,
                    hp = e_alive and (cached and cached.hp or 600) or 0,
                    max_hp = cached and cached.max_hp or 600,
                    mana = cached and cached.mana or 300,
                    max_mana = cached and cached.max_mana or 300,
                    attack_damage = cached and cached.attack_damage or 50,
                    move_speed = cached and cached.move_speed or 300,
                    level = e_lvl,
                    is_alive = e_alive,
                    armor = cached and cached.armor or 2.0,
                    is_attacking = false,
                    status_flags = 0,
                    items = cached and cached.items or {},
                }
                enemy_fog_cache[epid] = snap
                table.insert(enemies_tbl, snap)
            end
        end
    end

    -- Creeps & Forge Spirits within interaction radius
    local forge_tbl = {}
    local ally_creeps_tbl = {}
    local ally_creep_units = {}
    for _, c in pairs(GetUnitList(UNIT_LIST_ALLIED_CREEPS) or {}) do
        if c ~= nil and c:IsAlive() and GetUnitToUnitDistance(bot, c) <= INTERACTION_RADIUS then
            local cuid = register_unit(c)
            local cname = safe_call(function() return c:GetUnitName() end, "")
            local cloc = c:GetLocation()
            local is_atk = is_unit_attacking(c)
            if string.find(cname, "forged_spirit") then
                table.insert(forge_tbl, {
                    uid = cuid,
                    x = cloc.x,
                    y = cloc.y,
                    z = cloc.z,
                    hp = c:GetHealth(),
                    max_hp = math.max(1, c:GetMaxHealth()),
                    is_attacking = is_atk,
                })
            else
                table.insert(ally_creeps_tbl, {
                    uid = cuid,
                    kind = classify_creep_kind(cname, c),
                    x = cloc.x,
                    y = cloc.y,
                    z = cloc.z,
                    hp = c:GetHealth(),
                    max_hp = math.max(1, c:GetMaxHealth()),
                    is_attacking = is_atk,
                })
                table.insert(ally_creep_units, c)
            end
        end
    end

    local enemy_creeps_tbl = {}
    local enemy_creep_units = {}
    local function add_enemy_creep_list(unit_list_id, max_dist)
        for _, c in pairs(GetUnitList(unit_list_id) or {}) do
            if c ~= nil and c:IsAlive() and GetUnitToUnitDistance(bot, c) <= max_dist then
                local cuid = register_unit(c)
                local cname = safe_call(function() return c:GetUnitName() end, "")
                local cloc = c:GetLocation()
                table.insert(enemy_creeps_tbl, {
                    uid = cuid,
                    kind = classify_creep_kind(cname, c),
                    x = cloc.x,
                    y = cloc.y,
                    z = cloc.z,
                    hp = c:GetHealth(),
                    max_hp = math.max(1, c:GetMaxHealth()),
                    is_attacking = is_unit_attacking(c),
                })
                table.insert(enemy_creep_units, c)
            end
        end
    end
    add_enemy_creep_list(UNIT_LIST_ENEMY_CREEPS, INTERACTION_RADIUS)
    add_enemy_creep_list(UNIT_LIST_NEUTRAL_CREEPS, 1600.0)

    -- Buildings (first pass registers UIDs, second pass resolves attack target_uid)
    local ally_bldg_raw = {}
    local enemy_bldg_raw = {}
    local function gather_buildings(list_id, dst)
        for _, b in pairs(GetUnitList(list_id) or {}) do
            local bkind, btier = classify_building(b)
            if bkind ~= nil then
                register_unit(b)
                table.insert(dst, { unit = b, kind = bkind, tier = btier })
            end
        end
    end
    gather_buildings(UNIT_LIST_ALLIED_BUILDINGS, ally_bldg_raw)
    gather_buildings(UNIT_LIST_ENEMY_BUILDINGS, enemy_bldg_raw)

    local function serialize_buildings(src, is_ally)
        local out = {}
        for _, item in ipairs(src) do
            local b = item.unit
            local bloc = b:GetLocation()
            local can_see = is_ally or safe_call(function() return b:CanBeSeen() end, false)
            local hp = 1800
            local max_hp = 1800
            local alive = true
            local invuln = false
            local tgt_uid = -1
            if can_see then
                hp = safe_call(function() return b:GetHealth() end, 1800)
                max_hp = math.max(1, safe_call(function() return b:GetMaxHealth() end, 1800))
                alive = safe_call(function() return b:IsAlive() end, true)
                invuln = safe_call(function() return b:IsInvulnerable() end, false)
                local tgt = safe_call(function() return b:GetAttackTarget() end, nil)
                tgt_uid = (tgt ~= nil and unit_to_uid[tgt]) or -1
            end
            table.insert(out, {
                uid = unit_to_uid[b] or -1,
                kind = item.kind,
                tier = item.tier,
                x = bloc.x,
                y = bloc.y,
                z = bloc.z,
                hp = hp,
                max_hp = max_hp,
                is_alive = alive,
                visible = can_see,
                invulnerable = invuln,
                target_uid = tgt_uid,
            })
        end
        return out
    end

    local ally_structs_tbl = serialize_buildings(ally_bldg_raw, true)
    local enemy_structs_tbl = serialize_buildings(enemy_bldg_raw, false)

    -- Tracking projectiles aimed at Invoker or nearby lane creeps
    local projectiles_tbl = {}
    local proj_targets = { bot }
    for i = 1, math.min(6, #ally_creep_units) do
        table.insert(proj_targets, ally_creep_units[i])
    end
    for i = 1, math.min(6, #enemy_creep_units) do
        table.insert(proj_targets, enemy_creep_units[i])
    end
    for _, tu in ipairs(proj_targets) do
        local incoming = safe_call(function() return tu:GetIncomingTrackingProjectiles() end, nil)
        if incoming ~= nil then
            local tuid = unit_to_uid[tu] or -1
            for _, p in pairs(incoming) do
                if p ~= nil and p.location ~= nil then
                    local is_ally_proj = false
                    if p.caster ~= nil then
                        is_ally_proj = safe_call(function() return p.caster:GetTeam() == my_team end, false)
                    end
                    local p_spd = p.speed
                    if (p_spd == nil or p_spd <= 0) and p.caster ~= nil then
                        p_spd = safe_call(function() return p.caster:GetAttackProjectileSpeed() end, 900.0)
                    end
                    table.insert(projectiles_tbl, {
                        is_ally = is_ally_proj,
                        x = p.location.x,
                        y = p.location.y,
                        z = p.location.z,
                        move_speed = p_spd or 900.0,
                        target_uid = tuid,
                    })
                    if #projectiles_tbl >= 16 then break end
                end
            end
        end
        if #projectiles_tbl >= 16 then break end
    end

    -- Available runes
    local runes_tbl = {}
    local rune_locs = { RUNE_POWERUP_1, RUNE_POWERUP_2, RUNE_BOUNTY_1, RUNE_BOUNTY_2 }
    for idx_r, rconst in ipairs(rune_locs) do
        if rconst ~= nil and GetRuneStatus(rconst) == RUNE_STATUS_AVAILABLE then
            local rloc = GetRuneSpawnLocation(rconst)
            -- Replays only contain runes our team can actually see; don't leak map-wide rune status.
            local rune_seen = rloc ~= nil
                and safe_call(function() return IsLocationVisible(rloc) end, true)
            if rune_seen then
                table.insert(runes_tbl, {
                    uid = 50 + idx_r,
                    rune_id = rconst,
                    rune_type = map_rune_type(GetRuneType(rconst)),
                    x = rloc.x,
                    y = rloc.y,
                    z = rloc.z,
                })
            end
        end
    end

    -- Allied wards
    local wards_tbl = {}
    for _, w in pairs(GetUnitList(UNIT_LIST_ALLIED_WARDS) or {}) do
        if w ~= nil and w:IsAlive() then
            local wloc = w:GetLocation()
            local wname = safe_call(function() return w:GetUnitName() end, "")
            table.insert(wards_tbl, {
                is_sentry = (string.find(wname, "sentry") ~= nil or string.find(wname, "true_sight") ~= nil),
                x = wloc.x,
                y = wloc.y,
                z = wloc.z,
            })
        end
    end

    live_units = tick_units

    return {
        game_time_sec = dota_t,
        is_daytime = is_day,
        team_id = team_id,
        ally_glyph_cooldown = glyph_cd,
        roshan_time_since_died = roshan_died,
        aegis_holder_uid = aegis_holder_uid,
        invoker = invoker_tbl,
        courier = courier_tbl,
        allies = allies_tbl,
        enemies = enemies_tbl,
        forge_spirits = forge_tbl,
        ally_creeps = ally_creeps_tbl,
        enemy_creeps = enemy_creeps_tbl,
        ally_structures = ally_structs_tbl,
        enemy_structures = enemy_structs_tbl,
        projectiles = projectiles_tbl,
        runes = runes_tbl,
        ally_wards = wards_tbl,
    }
end

local function find_castable_ability(bot, cmd)
    if cmd.is_item then
        if type(cmd.item_aliases) == "table" and #cmd.item_aliases > 0 then
            for _, alias in ipairs(cmd.item_aliases) do
                for _, s in ipairs({ 0, 1, 2, 3, 4, 5, 15, 16 }) do
                    local it = safe_call(function() return bot:GetItemInSlot(s) end, nil)
                    if it ~= nil and safe_call(function() return it:GetName() end, "") == alias then
                        if safe_call(function() return it:IsFullyCastable() end, false) then
                            return it, alias
                        end
                    end
                end
            end
        end
        for _, s in ipairs({ 0, 1, 2, 3, 4, 5, 15, 16 }) do
            local it = safe_call(function() return bot:GetItemInSlot(s) end, nil)
            if it ~= nil and safe_call(function() return it:GetName() end, "") == cmd.ability then
                if safe_call(function() return it:IsFullyCastable() end, false) then
                    return it, cmd.ability
                end
            end
        end
        return nil, nil
    end

    local ab = bot:GetAbilityByName(cmd.ability or "")
    if ab == nil then return nil, nil end
    if safe_call(function() return ab:IsHidden() end, false) then return nil, nil end
    if not safe_call(function() return ab:IsFullyCastable() end, false) then return nil, nil end
    return ab, cmd.ability
end

local function buy_item_recursive(bot, item_name, depth)
    if depth > 4 then return false end
    local comps = safe_call(function() return GetItemComponents(item_name) end, nil)
    if comps ~= nil and #comps > 0 and type(comps[1]) == "table" and #comps[1] > 0 then
        for _, sub in ipairs(comps[1]) do
            if bot:FindItemSlot(sub) < 0 then
                if buy_item_recursive(bot, sub, depth + 1) then
                    return true
                end
            end
        end
    end
    local res = safe_call(function() return bot:ActionImmediate_PurchaseItem(item_name) end, -1)
    return res == PURCHASE_ITEM_SUCCESS
end

local function execute_actions(bot, actions)
    if type(actions) ~= "table" or #actions == 0 then return end
    local issued_unit_order = false
    local orb_presses = 0
    local other_order = false

    local function log_first(kind, detail)
        if not first_exec_logged then
            print("[INJOKER_BOT] First action executed: type=" .. tostring(kind) .. " " .. tostring(detail or ""))
            first_exec_logged = true
        end
    end

    local function move_to(v)
        other_order = true
        last_resume = { kind = "move", v = v }
        if issued_unit_order and type(bot.ActionQueue_MoveToLocation) == "function" then
            bot:ActionQueue_MoveToLocation(v)
        else
            bot:Action_MoveToLocation(v)
            issued_unit_order = true
        end
    end

    local function attack_move(v)
        other_order = true
        last_resume = { kind = "attack_move", v = v }
        if issued_unit_order and type(bot.ActionQueue_AttackMove) == "function" then
            bot:ActionQueue_AttackMove(v)
        else
            bot:Action_AttackMove(v)
            issued_unit_order = true
        end
    end

    local function attack_unit(target)
        other_order = true
        last_resume = { kind = "attack_unit", target = target }
        if issued_unit_order and type(bot.ActionQueue_AttackUnit) == "function" then
            bot:ActionQueue_AttackUnit(target, false)
        else
            bot:Action_AttackUnit(target, false)
            issued_unit_order = true
        end
    end

    local function pickup_rune(rune_id, fallback_vec)
        other_order = true
        last_resume = nil
        if rune_id ~= nil then
            if issued_unit_order and type(bot.ActionQueue_PickUpRune) == "function" then
                bot:ActionQueue_PickUpRune(rune_id)
            else
                bot:Action_PickUpRune(rune_id)
                issued_unit_order = true
            end
        else
            move_to(fallback_vec)
        end
    end

    local function use_ability(ab)
        if issued_unit_order and type(bot.ActionQueue_UseAbility) == "function" then
            bot:ActionQueue_UseAbility(ab)
        else
            bot:Action_UseAbility(ab)
            issued_unit_order = true
        end
    end

    local function use_ability_loc(ab, loc)
        other_order = true
        last_resume = nil
        if issued_unit_order and type(bot.ActionQueue_UseAbilityOnLocation) == "function" then
            bot:ActionQueue_UseAbilityOnLocation(ab, loc)
        else
            bot:Action_UseAbilityOnLocation(ab, loc)
            issued_unit_order = true
        end
    end

    local function use_ability_entity(ab, target)
        other_order = true
        last_resume = nil
        if issued_unit_order and type(bot.ActionQueue_UseAbilityOnEntity) == "function" then
            bot:ActionQueue_UseAbilityOnEntity(ab, target)
        else
            bot:Action_UseAbilityOnEntity(ab, target)
            issued_unit_order = true
        end
    end

    local function use_ability_tree(ab, tree)
        other_order = true
        last_resume = nil
        if issued_unit_order and type(bot.ActionQueue_UseAbilityOnTree) == "function" then
            bot:ActionQueue_UseAbilityOnTree(ab, tree)
        else
            bot:Action_UseAbilityOnTree(ab, tree)
            issued_unit_order = true
        end
    end

    for _, cmd in ipairs(actions) do
        local kind = cmd.type
        if kind == "upgrade_ability" then
            local ab = bot:GetAbilityByName(cmd.ability or "")
            if ab ~= nil and safe_call(function() return ab:CanAbilityBeUpgraded() end, false) then
                bot:ActionImmediate_LevelAbility(cmd.ability)
                log_first(kind, cmd.ability)
            end
        elseif kind == "buy_item" then
            if cmd.item and cmd.item ~= "" then
                buy_item_recursive(bot, cmd.item, 0)
                log_first(kind, cmd.item)
            end
        elseif kind == "move_pos" and bot:IsAlive() then
            local v = Vector(cmd.x or 0, cmd.y or 0, cmd.z or 0)
            move_to(v)
            log_first(kind, string.format("(%.0f, %.0f)", cmd.x or 0, cmd.y or 0))
        elseif kind == "attack_move" and bot:IsAlive() then
            local v = Vector(cmd.x or 0, cmd.y or 0, cmd.z or 0)
            attack_move(v)
            log_first(kind, string.format("(%.0f, %.0f)", cmd.x or 0, cmd.y or 0))
        elseif kind == "attack_target" and bot:IsAlive() then
            local target = cmd.uid and live_units[cmd.uid] or nil
            if target ~= nil and safe_call(function() return target:IsAlive() end, false) then
                attack_unit(target)
                log_first(kind, cmd.label or cmd.uid)
            end
        elseif kind == "pickup_rune" and bot:IsAlive() then
            pickup_rune(cmd.rune_id, Vector(cmd.x or 0, cmd.y or 0, 0))
            log_first(kind, cmd.rune_id)
        elseif kind == "stop" and bot:IsAlive() then
            other_order = true
            last_resume = nil
            bot:Action_ClearActions(false)
            issued_unit_order = true
            log_first(kind, "")
        elseif kind == "hold" and bot:IsAlive() then
            other_order = true
            last_resume = nil
            bot:Action_ClearActions(true)
            issued_unit_order = true
            log_first(kind, "")
        elseif kind == "cast_no_target" and bot:IsAlive() then
            local ab, resolved = find_castable_ability(bot, cmd)
            if ab ~= nil then
                if resolved == "invoker_quas" then push_orb_ring(0)
                elseif resolved == "invoker_wex" then push_orb_ring(1)
                elseif resolved == "invoker_exort" then push_orb_ring(2)
                end
                if resolved == "invoker_quas" or resolved == "invoker_wex" or resolved == "invoker_exort"
                    or resolved == "invoker_invoke" then
                    orb_presses = orb_presses + 1
                else
                    other_order = true
                    last_resume = nil
                end
                use_ability(ab)
                log_first(kind, resolved)
            end
        elseif kind == "cast_pos" and bot:IsAlive() then
            local ab, resolved = find_castable_ability(bot, cmd)
            if ab ~= nil then
                local loc = Vector(cmd.x or 0, cmd.y or 0, cmd.z or 0)
                if resolved == "item_tango" or resolved == "item_tango_single" then
                    local trees = safe_call(function() return bot:GetNearbyTrees(600) end, nil)
                    if trees ~= nil and #trees > 0 then
                        use_ability_tree(ab, trees[1])
                        log_first(kind, resolved)
                    end
                elseif bit and ABILITY_BEHAVIOR_NO_TARGET and bit.band(ab:GetBehavior(), ABILITY_BEHAVIOR_NO_TARGET) ~= 0 then
                    use_ability(ab)
                    log_first(kind, resolved)
                else
                    use_ability_loc(ab, loc)
                    log_first(kind, resolved)
                end
            end
        elseif kind == "cast_target" and bot:IsAlive() then
            local ab, resolved = find_castable_ability(bot, cmd)
            local target = cmd.uid and live_units[cmd.uid] or nil
            if ab ~= nil and target ~= nil and safe_call(function() return target:IsAlive() end, false) then
                if bit and ABILITY_BEHAVIOR_POINT and bit.band(ab:GetBehavior(), ABILITY_BEHAVIOR_UNIT_TARGET) == 0 then
                    use_ability_loc(ab, target:GetLocation())
                else
                    use_ability_entity(ab, target)
                end
                log_first(kind, resolved)
            end
        end
    end

    -- Orbs/Invoke never interrupt orders in the real game, but Action_UseAbility clears the bot's
    -- action queue: an orb press cancels the current walk and the hero freezes (e.g. in fountain
    -- after respawn). When a phrase only pressed orbs/Invoke, re-queue the previous move order.
    if orb_presses > 0 and not other_order and last_resume ~= nil and bot:IsAlive() then
        local r = last_resume
        local fn, arg = bot.ActionQueue_MoveToLocation, r.v
        if r.kind == "attack_move" then
            fn = bot.ActionQueue_AttackMove
        elseif r.kind == "attack_unit" then
            fn, arg = bot.ActionQueue_AttackUnit, r.target
            if arg == nil or not safe_call(function() return arg:IsAlive() end, false) then
                fn = nil
                last_resume = nil
            end
        end
        if fn == nil then
            -- target died: nothing to resume
        elseif type(fn) == "function" then
            if r.kind == "attack_unit" then fn(bot, arg, false) else fn(bot, arg) end
        elseif not resume_missing_logged then
            print("[INJOKER_BOT] WARNING: ActionQueue_* missing; orb presses will keep cancelling movement")
            resume_missing_logged = true
        end
    end
end

local function think_impl()
    local bot = GetBot()
    if bot == nil or not bot:IsHero() or bot:IsIllusion() then return end

    if not start_logged then
        print(
            "[INJOKER_BOT] Loaded hero="
                .. tostring(safe_call(function() return bot:GetUnitName() end, "?"))
                .. " json="
                .. tostring(json ~= nil)
                .. " state="
                .. tostring(GetGameState())
        )
        start_logged = true
    end

    if json == nil then
        if not error_logged then
            print("[INJOKER_BOT] ERROR: Failed to load JSON module (ts_libs/utils/json or game/dkjson).")
            error_logged = true
        end
        return
    end

    local gs = GetGameState()
    if gs ~= GAME_STATE_PRE_GAME and gs ~= GAME_STATE_GAME_IN_PROGRESS then
        return
    end

    -- Execute buffered HTTP response synchronously inside Think() before tick throttling.
    if pending_actions ~= nil then
        local to_run = pending_actions
        pending_actions = nil
        local ok_exec, exec_err = pcall(execute_actions, bot, to_run)
        if not ok_exec and not error_logged then
            print("[INJOKER_BOT] execute_actions error: " .. tostring(exec_err))
            error_logged = true
        end
    end

    local dt = DotaTime()
    if last_dota_time ~= nil and dt < last_dota_time - 10.0 then
        reset_local_state()
    end
    last_dota_time = dt

    local now = GameTime()
    maybe_use_courier(bot, now)

    if inflight and (now - inflight_since > HTTP_TIMEOUT) then
        inflight = false
    end
    if inflight or (now - last_sent_time < TICK_INTERVAL) then
        return
    end
    last_sent_time = now

    local req = make_post_request("/tick")
    if req == nil then
        if not req_nil_logged then
            print(
                "[INJOKER_BOT] ERROR: HTTP request creation returned nil (CreateHTTPRequest="
                    .. type(CreateHTTPRequest)
                    .. ", CreateRemoteHTTPRequest="
                    .. type(CreateRemoteHTTPRequest)
                    .. ")"
            )
            req_nil_logged = true
        end
        return
    end

    local obs = collect_observation(bot)
    local payload = json.encode(obs)

    inflight = true
    inflight_since = now
    req:SetHTTPRequestRawPostBody("application/json", payload)
    req:Send(function(res)
        inflight = false
        local body = ""
        local status = nil
        local keys_info = ""
        if type(res) == "table" then
            status = res.StatusCode or res.status
            body = tostring(res.Body or res.body or "")
            if not resp_logged then
                local ks = {}
                for k, _ in pairs(res) do
                    table.insert(ks, tostring(k))
                end
                table.sort(ks)
                keys_info = " keys=" .. table.concat(ks, ",")
            end
        else
            body = tostring(res or "")
        end

        if not resp_logged then
            print(
                "[INJOKER_BOT] First HTTP reply type="
                    .. type(res)
                    .. " status="
                    .. tostring(status)
                    .. " bytes="
                    .. tostring(#body)
                    .. keys_info
            )
            resp_logged = true
        end

        if type(res) == "table" and status ~= nil and status ~= 200 then
            if not http_err_logged then
                print("[INJOKER_BOT] HTTP error status=" .. tostring(status) .. " body=" .. string.sub(body, 1, 200))
                http_err_logged = true
            end
            return
        end
        if body == "" then
            if not http_err_logged then
                print("[INJOKER_BOT] Empty HTTP response from 127.0.0.1:8765 (is injoker-serve running?)")
                http_err_logged = true
            end
            return
        end

        local ok_dec, decoded = pcall(json.decode, body)
        if not ok_dec or type(decoded) ~= "table" then
            if not error_logged then
                print("[INJOKER_BOT] JSON decode failed: " .. tostring(decoded) .. " body=" .. string.sub(body, 1, 160))
                error_logged = true
            end
            return
        end

        pending_actions = decoded.actions
    end)
end

function Think()
    local ok, err = pcall(think_impl)
    if not ok and not error_logged then
        print("[INJOKER_BOT] Think error: " .. tostring(err))
        error_logged = true
    end
end

local function minion_think_impl(hMinionUnit)
    if hMinionUnit == nil or not hMinionUnit:IsAlive() or hMinionUnit:IsNull() then return end
    local owner = GetBot()
    if owner == nil then return end

    local target = safe_call(function() return owner:GetAttackTarget() end, nil)
    if target == nil or not target:IsAlive() then
        local heroes = safe_call(function() return hMinionUnit:GetNearbyHeroes(1200, true, BOT_MODE_NONE) end, nil)
        if heroes ~= nil and #heroes > 0 then
            target = heroes[1]
        end
    end
    if target == nil then
        local creeps = safe_call(function() return hMinionUnit:GetNearbyCreeps(1200, true) end, nil)
        if creeps ~= nil and #creeps > 0 then
            local weakest = creeps[1]
            for _, cr in ipairs(creeps) do
                if cr:GetHealth() < weakest:GetHealth() then
                    weakest = cr
                end
            end
            target = weakest
        end
    end
    if target ~= nil and target:IsAlive() then
        hMinionUnit:Action_AttackUnit(target, false)
    elseif owner:IsAlive() and GetUnitToUnitDistance(hMinionUnit, owner) > 500 then
        hMinionUnit:Action_MoveToLocation(owner:GetLocation())
    end
end

-- Controls Invoker's Forged Spirits cleanly when summoned.
function MinionThink(hMinionUnit)
    local ok, err = pcall(minion_think_impl, hMinionUnit)
    if not ok and not error_logged then
        print("[INJOKER_BOT] MinionThink error: " .. tostring(err))
        error_logged = true
    end
end
