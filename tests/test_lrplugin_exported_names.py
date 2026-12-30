"""The Lightroom plug-in finds exported copies whose names differ from the originals.

Runs ``facet.lrplugin/FacetExportedNames.lua`` through ``buildPlan`` under the
Lua runtime and SDK stubs of ``tests/test_lrplugin_apply.py``.
"""

from __future__ import annotations

import pytest

from tests import test_lrplugin_apply as harness
from tests.test_lrplugin_apply import _manifest, _photo, _preferences

lua = harness.lua
hooks = harness.hooks

CATALOG_ROOT = 'Z:\\Photos'
FACET_ROOT = '/data/photos'
FOLDER = '\\2025\\day\\'


def _module(lua):
    return lua.eval("require 'FacetExportedNames'")


def _plan(lua, hooks, originals, copies, rule='export_{name}', selected=None, folder_readable=True):
    """Plan for ``selected`` (default: all) of ``originals`` against ``copies``; returns (plan, log, photos)."""
    manifest = _manifest(lua, [
        _photo(path=f'{FACET_ROOT}/2025/day/{name}', star_rating=stars) for name, stars in copies.items()])
    by_photo, photos = lua.table(), {}
    for number, name in enumerate(originals):
        path = CATALOG_ROOT + FOLDER + name
        photo = lua.globals().facet_test_make_photo(path)
        by_photo[photo] = lua.table_from({'path': path, 'rating': 0, 'pickStatus': 0})
        photos[(number, name)] = photo
    catalog = lua.globals().facet_test_make_catalog(by_photo)
    in_folder = lua.table_from(list(photos.values()))
    asked = []

    def folder_by_path(_catalog, path):
        asked.append(path)
        return lua.table_from({'getPhotos': lambda *_: in_folder}) if folder_readable else None

    catalog.getFolderByPath = folder_by_path
    scope = lua.table_from([p for (_, name), p in photos.items() if selected is None or name in selected])
    logger = lua.globals().facet_test_make_logger()
    preferences = _preferences(lua, catalogPrefix=CATALOG_ROOT, manifestPrefix=FACET_ROOT)
    module = _module(lua)
    finder = module.newFinder(catalog, manifest.photos, module.parseRule(rule)) if rule else None
    plan = hooks.buildPlan(
        catalog, scope, hooks.buildIndex(manifest), hooks.buildGroupIndex(manifest), preferences,
        lua.globals().facet_test_make_progress(), logger, finder)
    assert set(asked) <= {CATALOG_ROOT + FOLDER.rstrip('\\')}
    assert len(asked) <= 1, 'a folder is read once'
    return plan, list(logger.lines.values()), photos


def _ratings(plan):
    return {entry.photo.path.rsplit('\\', 1)[-1]: entry.rating for entry in plan.entries.values()}


def _counts(plan):
    return plan.matched, plan.unclear, plan.unmatched


@pytest.mark.parametrize('rule,copy', [
    ('export_{name}', 'export_IMG_1.jpg'),
    ('{name}-web', 'IMG_1-web.jpg'),
    ('{name}', 'IMG_1.jpg'),
    (' EXPORT_{name} ', 'export_img_1.JPG'),
])
def test_a_copy_is_found_by_the_naming_rule(lua, hooks, rule, copy):
    plan, _, _ = _plan(lua, hooks, ['IMG_1.CR3'], {copy: 4}, rule=rule)
    assert _counts(plan) == (1, 0, 0)
    assert _ratings(plan) == {'IMG_1.CR3': 4}


def test_without_a_rule_a_renamed_copy_is_not_found(lua, hooks):
    plan, _, _ = _plan(lua, hooks, ['IMG_1.CR3'], {'export_IMG_1.jpg': 4}, rule=None)
    assert _counts(plan) == (0, 0, 1)


def test_a_path_that_is_in_the_manifest_wins_over_the_rule(lua, hooks):
    plan, _, _ = _plan(lua, hooks, ['IMG_1.jpg'], {'IMG_1.jpg': 2, 'export_IMG_1.jpg': 5})
    assert _ratings(plan) == {'IMG_1.jpg': 2}


def test_a_numbered_copy_counts_only_without_a_plain_one(lua, hooks):
    plan, _, _ = _plan(lua, hooks, ['A.CR3', 'B.CR3'], {'export_A-2.jpg': 3, 'export_B.jpg': 4, 'export_B-2.jpg': 1})
    assert _ratings(plan) == {'A.CR3': 3, 'B.CR3': 4}


def test_a_numbered_copy_of_another_original_is_not_taken(lua, hooks):
    plan, _, _ = _plan(lua, hooks, ['A.CR3', 'A-2.CR3'], {'export_A-2.jpg': 3})
    assert _ratings(plan) == {'A-2.CR3': 3}
    assert _counts(plan) == (1, 0, 1)


@pytest.mark.parametrize('originals,copies', [
    (['A.CR3', 'A.JPG'], {'export_A.jpg': 3}),
    (['A.CR3', 'A.JPG'], {'export_A.jpg': 3, 'export_A-2.jpg': 4}),
    (['A.CR3'], {'export_A.jpg': 3, 'export_A.tif': 4}),
    (['A.CR3'], {'export_A-2.jpg': 3, 'export_A-3.jpg': 4}),
])
def test_more_than_one_fit_is_left_alone_and_logged(lua, hooks, originals, copies):
    plan, log, _ = _plan(lua, hooks, originals, copies, selected=['A.CR3'])
    assert _counts(plan) == (0, 1, 0)
    assert plan.entryCount == 0
    assert [line for line in log if line.startswith('UNCLEAR ') and 'A.CR3' in line]


def test_virtual_copies_share_their_masters_match(lua, hooks):
    plan, _, _ = _plan(lua, hooks, ['A.CR3', 'A.CR3'], {'export_A.jpg': 3})
    assert _counts(plan) == (2, 0, 0)


def test_an_unreadable_folder_matches_nothing(lua, hooks):
    plan, _, _ = _plan(lua, hooks, ['A.CR3'], {'export_A.jpg': 3}, folder_readable=False)
    assert _counts(plan) == (0, 1, 0)


@pytest.mark.parametrize('rule', ['export_', '{name}{name}', 'sub/{name}', 'sub\\{name}'])
def test_an_unusable_rule_is_refused(lua, rule):
    parsed, message = _module(lua).parseRule(rule)
    assert parsed is None
    assert '{name}' in message


@pytest.mark.parametrize('rule', ['', '  ', None])
def test_an_empty_rule_switches_the_matching_off(lua, rule):
    assert _module(lua).parseRule(rule) is None


def test_the_preview_and_summary_name_the_unclear_photos(lua, hooks):
    plan, _, _ = _plan(lua, hooks, ['A.CR3', 'A.JPG', 'B.CR3'], {'export_A.jpg': 3, 'export_B.jpg': 4})
    manifest = _manifest(lua, [_photo(path=f'{FACET_ROOT}/x.jpg')])
    preview = hooks.previewMessage(plan, manifest, hooks.buildIndex(manifest), _preferences(lua))
    assert 'UNCLEAR, left alone (more than one original or copy fits): 2' in preview
