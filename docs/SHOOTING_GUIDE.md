# Shooting guide for test brackets

Follow this when shooting new houses, so the results are a fair test.

## Camera settings

| Setting | Do | Why |
|---|---|---|
| Format | **RAW** (DNG on phones). RAW+JPEG is fine; only RAW is needed | RAW has more detail in windows and shadows |
| Bracket | **3 shots: −2, 0, +2 EV** (5 shots also fine) | Covers bright windows and dark corners |
| Lens / zoom | **One lens, same zoom for every shot of a bracket** (1× or 0.5×, never mixed within a bracket) | Mixed lenses give different sizes; the extra frames are dropped. Each bracket may use either lens: TrueVertical reads the focal length from the file |
| Holding | **Tripod if possible**; otherwise hold still, elbows in | Movement causes double edges and crops |
| Height and angle | Chest height, camera **level** (not pointing up or down) | Less for TrueVertical to fix |
| Gap | Pause a few seconds between brackets | Keeps brackets apart when grouping |
| Movement | Avoid people, pets or swaying curtains during a bracket, except the one deliberate test below | De-ghosting fixes small movement, but replaced areas are a little noisier |

## What to shoot per house

- All main rooms: kitchen, bathroom(s), bedrooms, living room.
- **Exteriors with sky**: front, back, from the street; some on a cloudy day.
- A few hard cases on purpose: dark room, bright window, room with a mirror.
- **Deliberate tests** (one each per house):
  - an exterior with **sky behind trees**, and one with **sky in a corner** between roofs (AeroSwap's weak spots);
  - a room with a **TV on or a curtain moving** (de-ghosting);
  - two rooms shot **tilted up a little**, with door frames in view (TrueVertical).
- About 15–20 brackets per house.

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
bracket,place,inside_or_outside,room,sky,notes
1,house2,inside,kitchen,no,
2,house2,outside,exterior,yes,cloudy sky
3,house2,inside,living_room,no,TV on (de-ghost test)
```

Labels are written **before** running the app, so the app's answers can be checked
against them honestly.

## The locked test house

Pick one house **before shooting** and **don't look at its results until the very end**. Don't change any
setting because of it. Its numbers are the ones to report, because no setting was
tuned on it.

## Privacy

- Phone photos contain **GPS location**. Keep them only in `data/` (gitignored); never
  commit, upload or share them.
- Ask the owner's permission before shooting. Avoid people, family photos and documents
  in frame; check mirrors.
