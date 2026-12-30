-- Finds the record of an exported copy whose file name differs from the
-- original in the catalog ("IMG_1.CR3" -> "export_IMG_1.jpg"). Used by
-- FacetApply.lua when the user gives the naming rule. A copy is only matched
-- when exactly one original can have produced it; everything else is reported
-- as unclear and left alone.

local LrTasks = import 'LrTasks'

local FacetCommon = require 'FacetCommon'

local FacetExportedNames = {}

local NAME_TOKEN = '{name}'

-- 'export_{name}' -> { before = 'export_', after = '' }, nil when the rule is
-- empty, nil plus a message when it cannot name a file.
function FacetExportedNames.parseRule(text)
    local rule = type(text) == 'string' and string.match(text, '^%s*(.-)%s*$') or ''
    if rule == '' then
        return nil
    end
    local first, last = string.find(rule, NAME_TOKEN, 1, true)
    if not first or string.find(rule, NAME_TOKEN, last + 1, true) or string.find(rule, '[/\\]') then
        return nil, 'The name of the exported copies must contain ' .. NAME_TOKEN
            .. ' exactly once and no folder, for example "export_' .. NAME_TOKEN .. '".'
    end
    return { before = string.sub(rule, 1, first - 1), after = string.sub(rule, last + 1) }
end

-- '/a/b/IMG_1.CR3' -> '/a/b', 'IMG_1'. The extension is dropped: an export
-- changes it.
local function splitPath(path)
    local directory, name = string.match(path, '^(.*)/([^/]+)$')
    if not directory then
        directory, name = '', path
    end
    return directory, string.match(name, '^(.+)%.[^.]*$') or name
end

local function append(lists, key, value)
    local list = lists[key]
    if not list then
        list = {}
        lists[key] = list
    end
    list[#list + 1] = value
end

-- `stems`: every record by folder and name without extension. `numbered`: the
-- same for names ending in '-2', '-3', ..., by the name before the number.
-- Lightroom adds that number when the target file already exists.
function FacetExportedNames.buildStemIndex(records)
    local index = { stems = {}, numbered = {} }
    for _, record in ipairs(records) do
        local path = type(record) == 'table' and FacetCommon.normalizePath(record.path)
        if path then
            local directory, stem = splitPath(string.lower(path))
            local key = directory .. '/' .. stem
            append(index.stems, key, record)
            local base = string.match(key, '^(.+)%-%d+$')
            if base then
                append(index.numbered, base, { key = key, record = record })
            end
        end
    end
    return index
end

-- Names of all photos in one catalog folder, not only the selected ones: a
-- second original with the same name (RAW beside JPEG) makes a copy unclear
-- whether or not it is selected. Returns nil when the folder cannot be read.
local function readFolderNames(catalog, catalogPath)
    local folderPath = string.match(catalogPath, '^(.*)[/\\][^/\\]+$')
    -- The SDK may yield while it reads, which a plain pcall does not allow.
    local ok, names = LrTasks.pcall(function()
        local folder = folderPath and catalog:getFolderByPath(folderPath)
        if not folder then
            return nil
        end
        local photos = folder:getPhotos(false)
        local metadata = catalog:batchGetRawMetadata(photos, { 'path' })
        local seen, found = {}, {}
        for _, photo in ipairs(photos) do
            local path = FacetCommon.normalizePath((metadata[photo] or {}).path)
            local key = path and string.lower(path)
            -- Virtual copies share the path of their master.
            if key and not seen[key] then
                seen[key] = true
                local _, stem = splitPath(key)
                found[stem] = (found[stem] or 0) + 1
            end
        end
        return found
    end)
    return ok and names or nil
end

-- Returns a function(catalogPath, mappedPath) -> record, unclear, lookedUpAs.
function FacetExportedNames.newFinder(catalog, records, rule)
    local index = FacetExportedNames.buildStemIndex(records)
    local before, after = string.lower(rule.before), string.lower(rule.after)
    local folders = {}

    return function(catalogPath, mappedPath)
        local directory, stem = splitPath(mappedPath)
        local lookedUpAs = directory .. '/' .. rule.before .. stem .. rule.after
        directory, stem = string.lower(directory), string.lower(stem)
        local key = directory .. '/' .. before .. stem .. after
        local exact, numbered = index.stems[key], index.numbered[key]
        if not exact and not numbered then
            return nil, false, lookedUpAs
        end

        if folders[directory] == nil then
            folders[directory] = readFolderNames(catalog, catalogPath) or false
        end
        local names = folders[directory]
        if not names or names[stem] ~= 1 then
            return nil, true, lookedUpAs
        end
        if exact then
            return #exact == 1 and exact[1] or nil, #exact > 1, lookedUpAs
        end

        -- 'export_IMG_1-2' may also be the copy of an original called 'IMG_1-2'.
        local owned = {}
        for name in pairs(names) do
            owned[directory .. '/' .. before .. name .. after] = true
        end
        local free = {}
        for _, candidate in ipairs(numbered) do
            if not owned[candidate.key] then
                free[#free + 1] = candidate.record
            end
        end
        return #free == 1 and free[1] or nil, #free > 1, lookedUpAs
    end
end

return FacetExportedNames
