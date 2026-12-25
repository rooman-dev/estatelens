# Where each control is now

The window was rebuilt around nine steps. Nothing was removed; this is where everything moved.

| Control | Before | Now |
|---|---|---|
| Input folder, Output folder (click, drop a folder, open in File Explorer, Ctrl+O) | Two cards on the left | Two buttons in the top bar |
| Process / Cancel / Resume | Top right | Same place, white with black text (Cancel is an outline) |
| Number of finished photos | Only the progress bar | Under the shoot name; the progress bar and messages stay at the bottom |
| Bracket list | Rows with file names under them | Thumbnail grid on the left; file names are in the Exposures step and in the tooltip |
| Quality check result | Tag and tooltip on the row | Line under the thumbnail, tooltip, and the Check step |
| Ten-segment strip and current step on a row | Row | Current step under the thumbnail; all steps in the step strip |
| Frames per bracket, folders found inside | Left, only when needed | Same |
| Scene tag (click to correct) | Row | Under the thumbnail, and **Correct the scene…** in the Scene step |
| Compare | Row, and under the photos | On the thumbnail, and under the photos |
| Middle exposure beside the finished photo, in full resolution | Always in the centre | **First and final**, under the photos |
| Pipeline tab: steps, results, times | Right tab | Step strip (result) and step details (facts and time) |
| Follow live | Pipeline tab | Above the grid, while processing |
| Now-processing picture | Pipeline tab | Exposures step in the strip |
| Half size | Settings tab | Exposures step |
| Align frames | Settings tab | Merge step |
| Straighten verticals | Settings tab | Straighten step |
| Contrast, Saturation (now "Colour strength"), Edit all, EchoLearn suggestion and Apply | Settings tab | Colour step |
| Replace skies, Default batch sky (now "Sky for the next run") | Settings tab | Sky step |
| Match lighting, Preview sky, Use my own sky, Save sky version, Back to photo, sky gallery | Under the photos | Sky step |
| Match tone | Settings tab | Match step |
| Web export | Settings tab | Export step |

## Settings by hand

The app decides first; you have the final say, photo by photo.

| Step | Control | Range | Automatic value |
|---|---|---|---|
| Straighten | Wall tilt | -10° to +10°, 0.1 steps; 0 is not straightened | The angle the app chose |
| Colour | Contrast, Colour strength | 1.0 to 3.0, 1.0 to 2.0 | 1.5, 1.10 |
| Colour | Brightness, Warmth, Shadows | -50 to +50 | 0 (no change) |
| Export | Size of the long side | 2048 px, 1600 px, full size | 2048 px |
| Export | JPEG quality | 60 to 100 | 85 |
| Export | Remove GPS | On or off | On |

- **Auto** is on until you change something. Turn it back on to use the app's values; turn it off
  again and yours come back.
- **Reset** goes back to automatic and forgets your values for that step.
- **Copy to all** gives the step's values to every other photo. It asks first and says how many change.
- Dragging shows a quick preview. The full file is made when you let go, starting at the step you
  changed. If that fails, the old file stays.
- Your values are saved with the shoot. With no photo selected, Colour and Export change the values
  for the whole shoot, used on the next Process.
- Wall tilt fixes walls that lean in or out. It does not level a photo taken with the camera held sideways.

New: clicking a step shows the photo before and after it. The pictures are small copies (at most
1200 px) made while processing. The last 10 photos stay in memory, the rest in a temporary folder
that is deleted when the window closes. A photo finished in an earlier session says
"No preview saved"; a step that never ran says "Not run".
