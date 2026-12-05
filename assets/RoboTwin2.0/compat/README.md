# Shared RoboTwin preparation fix

`bottles.py` is the single source of the failed-expert-plan guard used by FAR and
L1FT. It applies only to `put_bottles_dustbin` while preparing an episode and
restores the native `play_once` method before policy rollout, including on errors.
Successful expert actions are unchanged. An already failed expert plan returning
`(None, [])` exits the bottle loop instead of indexing the empty action list; the
expert remains unsuccessful and its task metadata is returned for scene setup.
Other exceptions are not suppressed.

The recorded simulator is FastWAM's bundled RoboTwin at
[`7faa71108368fbb3b6885649f112af607427a2d4`](https://github.com/yuantianyuan01/FastWAM/tree/7faa71108368fbb3b6885649f112af607427a2d4/third_party/RoboTwin).
`simulator_files.json` retains the original three source hashes used by FAR's
existing-runtime setup check. Neither loader rewrites simulator files on disk.

Official RoboTwin fixed the action indexing in
[PR #528](https://github.com/RoboTwin-Platform/RoboTwin/pull/528). Its fixed revision
also includes unrelated scene-generation changes: model IDs are sorted through
`Path.glob`, and clutter bounds no longer accumulate between the two scene
initializations. Switching the complete simulator would change the recorded
evaluation scenes, so both projects retain the existing runtime and share this
narrow fix instead. FAR's separate clutter isolation remains unchanged.

The repository keeps one implementation here. Both projects bundle this file
when building distributions so installed packages do not depend on the other
project's source directory.
