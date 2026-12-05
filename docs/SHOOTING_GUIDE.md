# Shooting guide for test brackets

Follow this when shooting new houses, so the results are a fair test.

## Camera settings

| Setting | Do | Why |
|---|---|---|
| Format | **RAW** (DNG on phones). RAW+JPEG is fine; only RAW is needed | RAW has more detail in windows and shadows |
| Bracket | **3 shots: −2, 0, +2 EV** (5 shots also fine) | Covers bright windows and dark corners |
| Lens / zoom | **One lens, same zoom for all shots** (on phones stay at 1×) | Mixed lenses give different sizes; the extra frames are dropped |
| Holding | **Tripod if possible**; otherwise hold still, elbows in | Movement causes double edges and crops |
| Height and angle | Chest height, camera **level** (not pointing up or down) | Less for TrueVertical to fix |
| Gap | Pause a few seconds between brackets | Keeps brackets apart when grouping |
| Movement | No people, pets or swaying curtains during a bracket | There is no de-ghosting |

## What to shoot per house

- All main rooms: kitchen, bathroom(s), bedrooms, living room.
- **Exteriors with sky**: front, back, from the street; some on a cloudy day.
- A few hard cases on purpose: dark room, bright window, room with a mirror.

## Folders

```
data/shoots/<place>/raw/      ← copy only the RAW (.dng) files here
data/shoots/<place>/out/      ← outputs
data/shoots/<place>/labels.csv
```

Use **one folder per place**. Don't mix houses, so results can be reported per house
and one house can be kept aside as the final test.

## Label sheet (write it on the day)

`labels.csv`, one line per bracket:

```
bracket,place,inside_or_outside,room,notes
1,house2,inside,kitchen,
2,house2,outside,exterior,cloudy sky
```

Labels are written **before** running the app, so the app's answers can be checked
against them honestly.

## The locked test house

Pick one house and **don't look at its results until the very end**. Don't change any
setting because of it. Its numbers are the ones to report, because no setting was
tuned on it.

## Privacy

- Phone photos contain **GPS location**. Keep them only in `data/` (gitignored); never
  commit, upload or share them.
- Ask the owner's permission before shooting. Avoid people, family photos and documents
  in frame; check mirrors.
