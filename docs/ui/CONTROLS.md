# Where each control is now

The window is built around nine modules. Nothing was removed; this is where everything moved.

| Control | Now |
|---|---|
| Open a shoot (Ctrl+O, drop a folder) | Start page, **File > Open shoot folder…**, or drop it anywhere on the window |
| Input and output folder cards (click, drop, open in File Explorer) | **Settings > Folders…**; also **File > Choose output folder…** and **File > Show…** |
| Close shoot | **File > Close shoot** (new; off while something is being processed) |
| Process | White button at the right of the module bar: **Process all**, **Process again**, **Stop** (was Cancel) or **Resume** |
| Number of finished photos, progress, messages | Under the photos. The output folder is in the tooltip of the last message |
| Photo list | Left. File names are in the Exposures module and in the tooltip |
| Quality result and warnings | Two or three words in the list, the full text in the yellow box on the right |
| Current step of a photo | In the list while it is processed, with a small progress line |
| Frames per photo, folders found inside | Above the list, only when needed |
| Scene, **Correct the scene…** | Scene module; also right click on a photo |
| Compare | Tools on the left; on a photo's picture in the list; right click on a photo; **View** menu |
| First and final | **Original**, in the tools |
| Zoom | Mouse wheel and double click as before, and **Zoom +**, **Zoom −**, **Fit**, **Move** in the tools |
| Both, Slide, Result (new) | Tools: two photos, one with a divider, or only the result |
| Steps, results, times | Module bar and **Result** on the right |
| Follow live | Switch above the list while processing |
| Half size | Exposures |
| Align frames | Merge |
| Straighten verticals | Straighten |
| Contrast, Colour strength, Brightness, Warmth, Shadows, Edit all, suggestion and Apply | Colour |
| Replace skies, Sky for the next run, Match lighting, Preview sky, Use my own…, Save version… (was Save sky version), Back to photo, sky gallery | Sky |
| Match tone | Match |
| Web export | Export |
| Reset, Copy to all photos | Bottom of the right panel in Straighten, Colour and Export |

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
- **Copy to all photos** gives the step's values to every other photo. It asks first and says how many change.
- Dragging shows a quick preview. The full file is made when you let go, starting at the step you
  changed. If that fails, the old file stays.
- Your values are saved with the shoot. With no photo selected, Colour and Export change the values
  for the whole shoot, used on the next Process.
- Wall tilt fixes walls that lean in or out. It does not level a photo taken with the camera held sideways.

Clicking a module shows the photo before and after it. The pictures are small copies (at most
1200 px) made while processing. The last 10 photos stay in memory, the rest in a temporary folder
that is deleted when the window closes. A photo finished in an earlier session says
"No preview saved"; a step that never ran says "Not run".
