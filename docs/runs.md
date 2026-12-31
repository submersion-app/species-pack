# Long runs

A training fetch takes a day and some runs take several. Any of them can
be paused, resumed after a reboot, or picked up by someone who did not
start it. This page is how a run is kept so that works.

## Before starting

A run starts on the maintainer's yes when it does any of these, and its
log says so:

- fetches from iNaturalist at scale (the fetch holds itself to
  iNaturalist's daily limits, but a full fetch uses them for a day or two);
- spends money (the cloud benchmark prints its estimate and asks);
- holds the machine for more than about an hour.

Check the disk first, and write the free space in the log. The fetch holds
one batch of photos at a time, but what it keeps, the scores and the packs
add up over a run, and other work on the machine can use space faster
than the run does.

## The work folder

One folder per run, outside every repository, beside the clones:
`../<what>-<when>`, for example `../naming-2026-12`. The repository's
`build/` is for short work; a multi-day run kept there is lost with the
worktree.

It holds:

- `env.sh`: the run's fixed points, sourced before every command.
- `progress.md`: the run log.
- one `.txt` file per command's output, named for the step.
- the packs, scores and training data the steps write.

`env.sh` pins what must not change under the run:

```bash
export TOOLS=/path/to/species-pack            # this repository's checkout
export SUBMERSION_APP=/path/to/submersion     # the app checkout the run measures through
export DATA=/path/to/naming-2026-12           # this folder
export PY=$TOOLS/.venv/bin/python
export CSV=$TOOLS/testdata/accuracy_set.csv
export BASE=$DATA/pack-<version>              # the base pack, downloaded at the start
```

The app checkout matters most. The training photos are embedded, and the
packs scored, through that checkout's `VisionPipeline.swift`. Use a
checkout that will not move during the run (a worktree of its own, not a
clone other work pulls into), and note its commit in the log.

## The run log

`progress.md` is one line per event, newest last, written when the event
happens, not afterwards. Times are UTC. A reader who was not there should
be able to tell from the last few lines what is running, where it will
resume and what the last result was.

Start it with the fixed points:

```markdown
# <What this run is for>

- Base pack: <version> (untrained), downloaded <date> (manifest sha256 <first 8 characters>...)
- species-pack: <commit>, branch <branch>
- App checkout: <path> at <commit>
- Plan: docs/design/plans/<file> in the app repository
- Disk free at start: 196 GB
```

Then one line for each of these:

| Event | What the line holds |
| --- | --- |
| A step starts | The full command, the process id, the output file, who said yes |
| A step ends | The headline figures, and where the full result is |
| A pause | Who asked, the process ids stopped, and where it will resume |
| A resume | The new process id |
| A failure | What failed, what was kept, the command to run again |
| A choice | What was chosen, by whom, and between what |

```markdown
- 2026-12-24T04:39Z paused at the maintainer's request (kill -STOP 36142 94893 94899): 68 of 358 batches done, batch 69 mid-embedding. Resume with kill -CONT on the same three.
- 2026-12-24T20:55Z fetch done: 358 of 358 batches. Training started (pid 41120, train.txt).
- 2026-12-24T21:00Z rows trained: validation top-1 <trained> against the name rows' <name rows>, as train.txt printed them. Settings in pack-trained/training.json.
```

Figures go in the log as they were printed. A figure remembered and typed
later is how a wrong number reaches the findings.

## Starting, pausing and resuming

Start a long command so it survives the terminal, keeps the Mac awake and
writes its output to a file:

```bash
cd $TOOLS && caffeinate -i nohup $PY -I fetch_training.py all --wait --pack $BASE --set $CSV --work $DATA/training > $DATA/fetch.txt 2>&1 &
```

The scripts are named relative to the repository, so start from it.

Write the run's process id in the log: `echo $!` straight after starting
it. That id is the run itself: `caffeinate` hands its process to the
command and keeps the Mac awake from a child of it. List the run's
children too:

```bash
pgrep -lP <pid>
```

One is that `caffeinate` helper; leave it alone, since without it the Mac
may sleep. The others are the run's own (the fetch runs the vision tool as
a child) and are paused and resumed with it.

- **Pause for a while:** `kill -STOP <pids>`, then `kill -CONT <pids>`.
  Nothing is lost.
- **Stop for a reboot:** `kill -TERM` the processes (after `-CONT`, if they
  were paused), then run the same command again. Every stage of the fetch
  resumes from what is on disk; training reruns from the start, or from its
  last save where the step keeps one.
- **Before resuming anything**, check that it is not already running:
  `ps -p <pid>` for the id in the log. Two copies of one step write over
  each other.

## Picking up a run someone else started

1. Read `progress.md` from the bottom until you reach the last step that
   ended. Everything after it is in flight or paused.
2. Check each process id named since then with `ps -p`.
3. Source `env.sh`. Do not substitute your own checkout for the one it
   names.
4. Check that the pipeline checkout is at the commit the log gives. If it
   moved, say so in the log before running anything.
5. Resume with the command the log gives, and write the resume line.

If the log and the disk disagree, stop and ask. The log is wrong more
often than the disk, but a guess here can cost a day.

## When the run ends

- Write the findings in the app repository's `docs/design/findings/` from
  the log and the result files, pass or fail. A failed gate is a finding.
- Fix any page here the run proved wrong, in the same pull request as the
  scripts it changed.
- Keep the work folder until the pack is published and its predecessor is
  no longer the rollback, or until the maintainer says the run is
  abandoned. The trained pack, its `training.json` and
  `training_photos.csv` are what a later run cannot recreate cheaply; the
  fetched inputs can be fetched again.
- Unpushed commits are part of the run. Push the branch (or open a draft
  pull request) before the work folder is the only place that explains
  them.
