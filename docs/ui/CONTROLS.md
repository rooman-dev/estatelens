# Where each control is now

The window is built around nine modules. Nothing was removed; this is where everything moved.

| Control | Now |
|---|---|
| Open a shoot (Ctrl+O, drop a folder) | Start page, **File > Open shoot folder…**, or drop it anywhere on the window |
| Input and output folder cards (click, drop, open in File Explorer) | **Settings > Folders…**; also **File > Choose output folder…** and **File > Show…** |
| Close shoot | **File > Close shoot** (new; off while something is being processed) |
| Process | White button at the right of the module bar: **Process all**, **Process again**, **Stop** (was Cancel) or, after a stop, **Resume**, which goes on without a new scan |
| Number of finished photos, progress, messages | Under the photos: "Photo 4: merging" during a run, "1 needs a look" and the output folder after it, "5 finished, 1 needs a look" when the shoot is opened again. The bar moves with every module that has ended. An old message goes away when you choose another photo or module |
| Pop-up messages | At the top of the photo area, in the middle, for a few seconds. Their text is not repeated under the photos |
| Photo list | Left. File names are in the Exposures module and in the tooltip |
| Quality result and warnings | Two or three words in the list, the full text in the yellow box on the right, on the page it is about. "Sky kept" is on Scene, Sky and Export; a photo that failed says so on every page |
| Current step of a photo | In the list while it is processed ("Merging, 3 of 9"), with a small progress line |
| Progress of a scan, **Cancel** (new) | Scanning page: files read, and the frames of the first five photos, each photo as soon as all its frames are read. It closes by itself |
| Frames per photo, folders found inside | Above the list, only when needed |
| Scene, **Correct the scene…** | **Change the result** in the Scene module; also right click on a photo |
| Compare | Tools on the left; on a photo's picture in the list; right click on a photo; **View** menu |
| First and final | **Original**, in the tools |
| Zoom | Mouse wheel and double click as before, and **Zoom +**, **Zoom −**, **Fit**, **Move** in the tools |
| Both, Slide, Result (new) | Tools: two photos, one with a divider, or only the result. Upright photos stand side by side, landscape photos one above the other |
| Steps, results, times | Module bar and **Result** on the right. Under each module: the time it took for the photo on screen, counting while it runs, nothing if it was not measured |
| Follow live | Switch above the list while processing |
| Half size | Merge: **Half size, for a quick look** |
| Align frames | Merge: **Line up frames** |
| Straighten verticals | Straighten: **Straighten photos** |
| Brightness, Contrast, Shadows, Warmth, Colour strength, Brighten dark rooms, suggestion and Apply | Colour |
| Edit all | Right end of the **Settings** heading in Colour and Export, beside whose values are shown |
| Sky for the next run and the preview's sky gallery | Sky: one grid. Clicking a sky chooses it for the next run; **Preview sky** tries it on this photo |
| Replace skies, Match lighting (now **Match the light**), Preview sky, Back to photo, Save version (was Save sky version) | Sky |
| Try window sky | Sky: for indoor photos, and for a photo set to Exterior that looks like a room (the network is less than 50% sure it is outside). Such a photo never gets a new sky by itself; **Preview sky** still works |
| Night look, Darkness | Sky: shown only for an evening or night sky (Blue Hour, Evening Glow, Starry Night, Dark Night). Darkens a daytime photo before the new sky goes in. On by itself for Starry Night and Dark Night. A photo that is already a night or dusk photo is not darkened |
| Evening Glow, Starry Night, Dark Night | Only for **Preview sky** and **Save version**. **Process all**, **Process again** and **Run on this photo** use Morning Cirrus instead, without Night look, and say so |
| **Kind of photo** in Scene | The main type, and a more specific one if the app is at least 60% sure: "Bedroom / living · Bedroom 92%". The specific type is only shown; it changes nothing. It is hidden if it does not fit the main type, also after you correct the scene, or if it would say the same (kitchen, bathroom) |
| **Result** in Sky | "Saved photo" is about the file on disk; text that starts with "Preview:" is about the picture you are trying. The page's blurred background is the new sky in the photo on screen; without a new sky it is plain. With the pink overlay on, the label reads "Pink = sky the app found" |
| Use my own… | Sky: adds your photo to the grid and chooses it. It is found again when the shoot is reopened |
| Match tone | Match: **Match photos in this shoot** |
| Web export | Export: **Save a web copy** |
| Copy to all | Beside Auto and Manual in Straighten, Colour and Export |
| Room Light (new) | **Light**, the last of the tools on the left, or **Modules > Room Light (AI)**. **Light** is grey until a finished photo is selected. See [Room Light](#room-light) below |
| Run on this photo (new) | Bottom of the right panel in every module |
| Process from the start (new) | **File** menu, after a run was stopped: every photo again, with the settings in the window |
| Reset | Bottom of the right panel in Merge, Straighten, Colour, Sky, Match and Export |

## Settings by hand

The app decides first; you have the final say, photo by photo.

| Step | Control | Range | Automatic value |
|---|---|---|---|
| Straighten | Wall tilt | -10° to +10°, 0.1 steps; 0 is not straightened | The angle the app chose |
| Straighten | Crop: Left, Right, Top, Bottom | 0 to 40% each, 0.5% steps; at least 30% of the width and height stays | 0 (nothing cut off) |
| Colour | Contrast, Colour strength | 1.0 to 3.0, 1.0 to 2.0 | 1.5, 1.10 |
| Colour | Brightness, Shadows, Warmth | -50 to +50 | 0 (no change) |
| Colour | Brighten dark rooms (whole shoot, next Process) | on or off | Off |
| Sky | Darkness (with Night look) | 0 to 100%; 0% leaves the photo as it is | 100% |
| Export | Web size (long side) | 2048 px, 1600 px, full size | 2048 px |
| Export | JPEG quality | 60 to 100 | 85 |
| Export | Remove GPS location | On or off | On |

- **Auto** is on until you change something. Turn it back on to use the app's values; turn it off
  again and yours come back.
- **Reset** goes back to automatic, forgets your values for that step and puts the switches on that page back.
- **Run on this photo** does the module's step for the selected photo only, with the settings on screen, and then
  the later steps that depend on it. Other photos and their files stay as they are. Exposures and Merge start from
  the camera files. So does every step of a photo that is not processed yet, or was finished in an earlier session
  (Match and Export need only the finished files). Check only looks at the camera files again.
- **Copy to all** gives the step's values to every other photo. It asks first and says how many change.
- Dragging shows a quick preview. The full file is made when you let go, starting at the step you
  changed. If that fails, the old file stays.
- Your values are saved with the shoot. With no photo selected, Colour and Export change the values
  for the whole shoot, used on the next Process.
- **Crop** cuts off the edges right after Straighten, so every later step, the finished photo and the web copy use
  the cropped photo. It belongs to one photo: **Copy to all** and **Reset** leave it alone, and **Reset crop** takes it
  back. It does not change Auto or the wall tilt, and works with **Straighten photos** off. If **Match photos in
  this shoot** is on, the photo is matched again.
- Wall tilt fixes walls that lean in or out. It does not level a photo taken with the camera held sideways.

## Room Light

A window of its own, opened with **Light** in the tools or **Modules > Room Light (AI)**, for the selected finished photo. It starts with one bulb.

| Control | What it does | Range | At the start |
|---|---|---|---|
| Round handles in the photo | Drag a bulb with the mouse, or move the chosen one with the arrow keys (Shift: larger steps) | anywhere in the photo | one bulb |
| Add light, Remove | Up to three bulbs; Remove takes the chosen one away | 0 to 3 | 1 |
| Strength | How bright the chosen bulb is | 0 to 100% | 30% (a second or third bulb: 38%) |
| Size | How far its light reaches | 5 to 60% of the photo's long side | 25% |
| Near / Far | How deep in the room it hangs | 0 to 100% away | 60% |
| Warm / Cool | The colour of its light | 2700 K to 6500 K | 3500 K |
| Darken room | Darkens the photo before the bulbs light it | 0 to 100% | 0% |
| Reset | One bulb and the first settings again | | |
| Hold to see the original | The finished photo without the light, while you hold it | | |
| Save version | Writes a new full-size file beside the finished photo, `..._light.jpg`, without location. A second one is `..._2_light.jpg`; nothing is ever overwritten | | |

- The handles are never in the saved photo, and the finished photo and its web copy stay as they are.
- The light is added by software. It has no real shadows or reflections.
- A strong bulb beside a window, a screen or a white wall makes it pale. Lower Strength, or move the bulb.

Clicking a module shows the photo before and after it. The pictures are small copies (at most
1200 px) made while processing. The last 10 photos stay in memory, the rest in a temporary folder
that is deleted when the window closes. A photo finished in an earlier session has
none: Straighten, Colour and Export show the camera photo beside the finished one, the other pages say
"No preview saved". A step that never ran says "Not run".
