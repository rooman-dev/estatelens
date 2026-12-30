# Results

What we tested, on how many photos, and what came out. Every number comes from a real run;
[TESTING.md](TESTING.md) says how each was measured.

**The photos:** 17 of our own (12 of a house, 5 of the university, three exposures each, Pixel 8), and public
photos with known answers. The public test photos of scene recognition were not used to teach it: we compared
them with all our training photos and with the 1.8 million its network learned from, and left out every match we found.

## Before and after

| What | Tested on | Before | After |
|---|---|---|---|
| Merging: photos finished | our 17 | 15 | **17** |
| Merging: "ghost" of a moving object (0 is perfect) | 1 made-up scene | 20.6 | **4.1** |
| Straightening: a true tilt of 15° is read as | simulated camera | 13.05° | **15.00°** |
| Inside or outside: right | 2,705 public photos | 2,536 (94%) | **2,622 (97%)** |
| Inside or outside: wrong | same | 34 | 27 (could be luck) |
| Room type: right | 457 public photos | 321 (70%) | **405 (89%)** |
| Room type: wrong | same | 9 | 2 (could be luck) |
| Room or outside: right | our 17 | 11 | **14** (1 wrong, 2 no answer) |
| Specific scene type (bedroom, stairs, garden...): right, of the photos it answers | 8,870 public photos of 13 types | no such answer | **95%** (87% to 100% by type; no answer for 30%) |
| Specific scene type: right | our 17 | no such answer | 4 (0 wrong, 13 no answer) |
| New sky where there must be none | 239 public photos | 41 | **1** |
| Real sky found and replaced | 80 public outdoor photos | not measured | 66 (83%) |
| Match: colour difference between photos | 9 rooms of our house | 3.80 | **1.16** |
| Location tags left in the web copy | 1 real photo | 16 | **0** |
| Covered lens: photos warned about by mistake | 1,294 public photos | no such check | **4** (0.3%) |
| Covered lens: made-up fingers and hands found | 475 public photos with one added | no such check | 334 (70%) |

"Before" is the version before each improvement; for scene recognition, version 3 against version 4.
No indoor photo of ours is called outdoors. Scene recognition takes about 0.02 seconds per photo.

**Automated tests:** 572, all run on 30 December 2026: 567 pass, 4 are skipped because their local photos are not on
this computer, and 1 fails on purpose (a known, documented difference).

## Known limits

- **Few places of our own.** 17 photos from two places, and we used them while building. Public photos are not
  merged house photos. The fair test is new houses, with no setting changed afterwards.
- **Specific scene types** are only shown, never used. On our own photos most get none. 12% of public photos of other places
  (a street, a pantry) are given one by mistake. Taught on Places365 photos, for research use only ([credit](README.md)).
- **Rooms:** about 1 in 9 public room photos gets "other" instead of a name.
- **Skies** behind trees, in haze or in small gaps are often left as they were. On 13 public house photos, 5 of 7
  real skies were replaced; the hardest photos were left out of that test.
- **Try window sky** has worked on only one real photo. Check each preview before saving.
- **Straightening** can still change its mind on photos with few straight lines (3 of 68 small changes),
  and it leaves some tilted photos alone.
- **Merging:** 2 of our 17 photos carry a "may not line up" warning. Things seen through window bars are only partly fixed.
- **Covered lens:** the warning finds dark shapes (86%) better than skin-coloured ones (55%), and it misses a hand
  against something equally dark. We have only one real example, the hand in house 1 photo 5, and it is found.
- **Room Light** adds light by software, without shadows or reflections. It looked good on the 6 rooms we tried, but a strong
  bulb beside a window, a screen or a white wall makes it pale. Checked by eye only.
- **Library skies are AI-made**, and the app says so.
- **For study use only:** our training photos are for research use, so a commercial product would need others.
