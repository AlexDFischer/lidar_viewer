# YALE (Yet Another Lidar Explorer)

YALE (Yet Another Lidar Explorer) is a native viewer and CLI for full-resolution LAS and LAZ. Use it
to inspect aerial LiDAR, compare classifications, and view point clouds
as shaded terrain meshes.

> **Platform support:** YALE is developed and tested on Linux. It **probably** works on macOS (Apple Silicon and Intel, macOS 12.3+), including the CLI and Rust kernels, though macOS support is untested—especially the OpenGL 2.1 interactive viewer. Windows is not currently supported.

## Install and open files

### Install from a release

Install the latest release on Linux (`x86_64` / `arm64`) or macOS (Apple Silicon / Intel):

```sh
curl -fsSL https://caves.science/install.sh | sh
```

Or download a release archive manually (`linux-x86_64`, `linux-arm64`, `macos-arm64`, or `macos-x86_64`), extract it, and run `./install.sh`:

```sh
tar -xzf yale-*.tar.gz
cd yale-*
./install.sh
```

`install.sh` installs Pixi if needed, copies YALE (with prebuilt Rust kernels and `example_settings.yaml`) into `~/.local/share/yale` without overwriting any existing `default_project/` or `settings.yaml`, sets up the Pixi environment, and symlinks `~/.local/bin/yale`.

### Run from a source checkout

Install Pixi, put a LAS or LAZ file where YALE can read it, and run
from the repository root. See the [Pixi installation page](https://pixi.prefix.dev/latest/installation/).

```sh
pixi install -e dev --locked
pixi run --locked viewer
```

YALE catalogs LAS/LAZ files in the startup folder, `default_project/` by
default. Set `default_folder` in [settings.yaml](settings.yaml) to change it.
Relative paths are resolved from the repository root. It opens the largest group sharing a coordinate
reference system and reports how many other tiles were found. Tiles
outside that group can be opened separately. YALE reads the catalog's
headers on startup and loads full-resolution points as needed near the
camera. You can also pass a single file explicitly.

```sh
pixi run --locked viewer /path/to/tile.laz
```

Use **File → Open folder** to switch projects for the current session.
YALE opens the selected folder’s catalog, saves downloads in that folder,
and stores its generated files in `.cache/full-resolution/` inside it.
Use `--tile-dir` to choose one or more source folders at startup. The first
folder holds downloads and caches by default. Use `--cache-dir` to choose
a different cache location at startup.

```sh
pixi run --locked viewer -- --tile-dir /path/to/project/tiles --cache-dir /path/to/project/cache
```

If the catalog is empty, select or download a local tile from the window.
**File → Open** or **Ctrl+O** accepts multiple files at once. Each open
replaces the current set. Tiles opened together must share their horizontal
and vertical coordinate reference systems. The first tile sets the initial
view and the reference width for the multi-tile drawing limits.

## Headless CLI

Once installed (`yale` on `PATH`) or via `pixi run yale ...`, YALE provides headless commands for bulk downloading and processing LiDAR tiles without launching the GUI:

```sh
# 1. (Optional, only for AWS Requester Pays) Sign in via AWS CLI
yale aws login [--profile PROFILE] [--sso] [--region REGION]

# 2. Bulk-download point clouds for 1 point, a 2-point rectangle, or a 3+ point polygon
yale download-point-clouds "32.04, -104.73" "32.06, -104.71" -o ./my_project/tiles

# 3. Build DEMs, export hillshade GeoTIFFs + sinkhole GeoJSONs, and optionally add to QGIS
yale hillshade-sinkholes -pc ./my_project/tiles --settings ./my_project/settings.yaml
```

You can also split DEM generation and hillshade/sinkhole extraction into separate steps:

```sh
yale dem ./my_project/tiles -o ./my_project/dems --settings ./my_project/settings.yaml
yale hillshade-sinkholes -d ./my_project/dems --settings ./my_project/settings.yaml
```

| Command | Purpose |
| --- | --- |
| `yale viewer [TILE]` | Launch the interactive OpenGL viewer. |
| `yale aws login` | Sign in to AWS (console or `--sso`) and verify/save the profile. |
| `yale download-point-clouds POINT [...]` | Search and download USGS point clouds (`--settings`, `-m/--method`, `-o/--output-dir`, `--radius-km`, `--dry-run`, `-y/--yes`). |
| `yale dem TILE_OR_DIR [...]` | Build bare-earth DEM caches and optional GeoTIFFs (`--settings`, `-o/--dem-folder`, `--cache-dir`). |
| `yale hillshade-sinkholes (-pc \| -d) PATH [...]` | Export hillshades, sinkhole GeoJSONs, and optional QGIS layers from point clouds (`-pc`) or GeoTIFF DEMs (`-d`). |

Run `yale <command> --help` for full options.

### Download from USGS

1. Under **File → Settings… (Point Cloud Downloads)**, choose **USGS National Map (free)** or
   **USGS S3 (Requester Pays)** and save. Then open **File → Download point clouds**.
2. Enter a WGS 84 latitude and longitude, or click **Use view center** when
   viewing a georeferenced tile. **Search distance** is the distance from
   the center to each side of the search area. The default is 1 km.
3. Click **Search**, check the LAS or LAZ files you want, and click
   **Download checked tiles**. Files go to the open folder by default.
   **Browse** changes the destination.
4. Click **Open downloaded tiles** to open the completed files as a new scene.
   Opening together requires compatible coordinate reference systems.

Search and transfers run in the background and can be cancelled.
YALE reuses valid local files where possible, verifies download sizes
when available, and preserves completed files if another transfer fails.
For a broad search, reduce the search distance if YALE reports that
the result list is incomplete. The free method uses the [USGS TNMAccess API](https://www.usgs.gov/faqs/there-api-accessing-national-map-data).

When you move the camera horizontally beyond all open tile bounds,
YALE first looks for a local LAS or LAZ tile covering its new position.
It searches the open folder and directories of explicitly opened tiles.
A compatible local file joins the scene
without a prompt or network request. YALE reads headers in the background
and reuses their bounds until the source files change.
The index lives at `.cache/full-resolution/local-tiles.sqlite3` inside the open folder.
Use a different `--cache-dir` to keep a separate index.

If there is no matching local file, YALE checks the selected download
method. The **Download tile?**
dialog lists the filenames, source, and sizes when available. When
multiple tiles cover the position, all start checked. Uncheck any you want
to skip. Press **Enter** for **Yes** or **Esc** for **No**. YALE adds compatible downloads to
the current scene and keeps the camera in place. A tile with a different
coordinate reference system is saved to disk and can be opened separately.

### Use AWS Requester Pays

Select **USGS S3 (Requester Pays)** in **File → Settings… (Point Cloud Downloads)** to see
AWS sign-in, current ledger usage, and monthly limits. Use an IAM user or
role with read access to `usgs-lidar` in `us-west-2`. See the
[USGS Requester Pays instructions](https://www.usgs.gov/media/files/lidar-point-cloud-aws-requester-pays-instructions).

- For **AWS console** sign-in, install AWS CLI v2.32 or later. Enter a
  profile name such as `lidar-viewer` and click **Sign in in browser**.
  The app uses `AWS_REGION` or `AWS_DEFAULT_REGION` for console sign-in
  when set, and defaults to `us-east-1`. See the [AWS CLI console sign-in guide](https://docs.aws.amazon.com/cli/latest/userguide/cli-configure-sign-in.html).
- For **IAM Identity Center**, configure the profile in a terminal with
  `aws configure sso --profile lidar-viewer`, then select that profile
  and sign in through YALE. See the [AWS CLI IAM Identity Center guide](https://docs.aws.amazon.com/cli/latest/userguide/cli-configure-sso.html).
- To use an existing profile, enter its name and select **Use credentials**.
  A complete `AWS_ACCESS_KEY_ID` and `AWS_SECRET_ACCESS_KEY` pair takes
  precedence, with `AWS_SESSION_TOKEN` when required. `AWS_PROFILE`
  overrides the saved profile choice when using profiles.

YALE stores only the selected profile name in
`~/.config/lidar_viewer/aws-profile.json` or under `$XDG_CONFIG_HOME`
when set. The AWS CLI manages temporary credentials and refresh tokens
in its own cache. Checking the credential source sends no S3 requests.

Geographic searches, including those triggered by navigation, use the public
USGS catalog to find tiles and estimate sizes. In paid mode, YALE maps
recognized project links with known sizes to S3. If the catalog is unavailable
or a project link does not match its S3 layout, paste the exact LAZ key or
`s3://usgs-lidar/Projects/…/tile.laz` into **Exact S3 object key**, set the
maximum transfer size, and click **Add to list**.

The paid confirmation shows the estimated charge for the checked tiles,
including size checks. After approval YALE first checks the full catalog
project path, including the LAZ directory. On HTTP 404 it can check up to two
shorter keys. It downloads the file if its size fits the approved maximum and
the ledger allows the GET request. The usage ledger at
`~/.config/lidar_viewer/aws-usage.sqlite3` uses configurable transfer rates
and starts with monthly limits of **$1 estimated** and **5 GiB**. Failed or
interrupted requests retain their reservations. Use AWS billing to verify
actual charges. See [AWS Requester Pays](https://docs.aws.amazon.com/AmazonS3/latest/userguide/ObjectsinRequesterPaysBuckets.html).

### Capture download errors

Launch YALE from a terminal to see the full text of download errors,
including the S3 keys it checked. To save the terminal output as well,
run this from the repository root.

```sh
pixi run --locked viewer 2>&1 | tee /tmp/yale.log
```

### What Pixi installs

| Part | Role |
| --- | --- |
| [pixi.toml](pixi.toml) | The viewer's Pixi workspace. Declares the supported platforms (`linux-64`, `linux-aarch64`, `osx-arm64`, `osx-64`), Conda-forge channel, dependencies, and named commands. |
| [pixi.lock](pixi.lock) | The resolved package builds. `--locked` checks the manifest against the lockfile and installs those builds. |
| `.pixi/` | The installed local environment. Pixi recreates it from the tracked manifest and lockfile. |
| Conda-forge | Supplies Python 3.13, NumPy, PyYAML, SciPy, PyQt6 and its Wayland plugin, PDAL and its Python bindings, PROJ, and SDL2. |
| Linux host | Supplies the graphics driver and desktop session for Qt's desktop OpenGL viewport. |

Pixi manages the Conda packages directly. A separate Conda installation
or `.venv/` is unnecessary.
The `yale` task shares one environment across the desktop app, LAZ
worker, and triangulation worker. The offscreen benchmark uses SDL2 for
its OpenGL context.

### Manual environments

To run without Pixi, set `PYTHONPATH=src` and launch `python -m yale`
from a Python environment with NumPy, PyYAML, PyQt6 or PySide6, SciPy,
PROJ, PDAL, and compatible OpenGL libraries (plus SDL2 for offscreen
benchmarks). To use a separate Python interpreter for the PDAL data
worker, set `POINT_CLOUD_PDAL_PYTHON` to that interpreter's path.

## Navigate and inspect

| Control | Action |
| --- | --- |
| **T / G**, scroll wheel | Move toward or away from what you are looking at, including elevation changes when the camera is tilted. |
| **W / S** | Move forward or backward at a fixed elevation. In top view, W moves toward the top of the screen. |
| **A / D**, **R / F** | Strafe left or right, or move straight up or down. |
| **Arrow keys**, left-drag | Rotate the view. **Ctrl+R** toggles whether the arrow keys orbit around the center point. |
| Right-drag | Pan by moving the camera. |
| **Home**, **Shift+T** | Fit the first opened tile in 3D or from directly above. |
| Left-click, **Ctrl+C** | Select a point, then copy its coordinates when available. The Selected point panel also has a copy button. |
| **Ctrl+K** | Focus the **Jump to point** box. |
| **C**, **Shift+G**, **P** | Cycle coloring, toggle ground only, or cycle the 1, 2, and 3 pixel point diameters. |
| **Ctrl+F**, **Esc** | Toggle faces across the scene, or close YALE. |

The view has a fixed 90° horizontal field of view. Move closer or farther
away to change how large the terrain appears. Translation speed scales
with distance to the center point. Drag the sidebar divider to resize it.
A guide follows the cursor until you release the divider. Use the arrow
beside each sidebar heading to expand or collapse its contents.

### Tile overview and classifications

**Tile overview** shows the opened tile bounds in gray, the camera
footprint in green, and the vantage point as a gold diamond. Positive
grid Y is up. The footprint shows where the view intersects the tile
bounds through the tile's elevation range, before terrain occlusion or
classification filtering. The map expands to keep the camera marker visible.
The FPS readout counts presented terrain frames and shows **Idle** when
redrawing stops.

In a multi-tile scene, tiles overlapping a one-tile-wide square around
the camera are eligible for drawing, up to four at a time. YALE clips
the displayed area beyond one tile width horizontally from the camera.
It loads nearby tiles as you move and releases distant GPU buffers.
Right-click a single tile to see its filename above its actions. Where
tiles overlap, hover over a filename to open that tile's submenu. Use the
tile actions to copy the filename, absolute path, or WGS 84
center, jump to the fitted top view, build a triangulation, or close the
tile. Closing unloads the tile without deleting its source or cache.

**Classifications** shows the LAS class codes, colors, point counts,
and percentages for tiles loaded for rendering. The counts include hidden
points. Use the checkboxes to filter points in classification, elevation,
or intensity mode. **Shift+G** toggles ground only and restores the
previous selection when turned off. Classifications are survey metadata
and can contain errors. Class names follow the [ASPRS LAS 1.4 specification](https://www.asprs.org/wp-content/uploads/2019/03/LAS_1_4_r14.pdf).

### Coordinates and source records

- **Coordinates** shows the frontmost point under the cursor. Over a gap it
  finds the point closest in screen pixels. When the cursor leaves the
  viewport, it shows the center point. Within the center radius, it picks
  the return nearest the camera. If the circle is empty, it picks the
  visible return closest to the center in screen pixels.
- The same section shows the camera's coordinates, elevation, azimuth,
  and inclination. Azimuth is clockwise from true north when WGS 84 is
  available and from grid north otherwise. The vertical view has no
  azimuth. Negative inclination looks down. Elevation uses the source
  vertical datum and units. A usable horizontal CRS and PROJ are required
  for WGS 84 output.
- In **Jump to point**, enter WGS 84 latitude and longitude separated by a
  comma, then press Enter. YALE finds the closest return horizontally
  within an opened tile and moves the camera to center it. It keeps the
  viewing angles and the distance to the previous center point. If the view
  has no visible returns, it uses the distance to the camera's reference
  tile center.
- **Selected point** shows the source record's classification, precise
  coordinates, and available attributes, including extra dimensions.
  Click within the selection radius to pick a point. Clicking farther
  away clears the selection. Hidden classes are excluded when picking
  points on tiles in point mode. The row after `GpsTime` shows UTC as
  `yyyy-mm-dd hh:mm:ss` when the file has enough timing information. A value that
  contains only seconds within a GPS week requires the week number.
  Copied locations use decimal latitude, longitude.

### Settings

Edit [settings.yaml](settings.yaml) for global defaults (restart YALE to
apply changes). Each project folder can also have its own `settings.yaml`
that overrides only the settings you want to change for that folder. When
YALE opens a project folder without a `settings.yaml`, it creates an
empty one with a comment pointing to the global [settings.yaml](settings.yaml).

- `keys` maps actions to a quoted key or chord such as `"J"` or `"Ctrl+O"`.
  The Navigation section displays the active bindings.
- `sidebar_sections` sets section order and startup expansion. Use
  `expanded: false` to start a section collapsed.
- `point_size_px` sets the startup diameter of point circles, 3 pixels by
  default. Use **Point diameter** in the sidebar to change it while viewing.
- `selection_radius_px` sets the maximum screen distance for a click
  selection. `navigation_center_radius_px` sets the radius for choosing a
  center return by camera distance. Both default to 10 pixels.
- `center_pick_backend` defaults to `auto`. On Linux, YALE uses a cached
  compiled Rust center picker built into `.cache/` by `pixi run build-kernels`,
  and falls back to Python/NumPy if the library is unavailable. Set
  `center_pick_backend: python` to use the Python/NumPy picker. Cursor and
  click picking continue to use Python/NumPy.
- `class_colors` accepts quoted `"#RRGGBB"` colors for LAS class codes
  0–255. Omitted codes use fallback colors.
- `dem_folder` (optional, unset by default; intended mainly for per-project
  `settings.yaml` files) sets a directory where YALE also exports
  georeferenced Float32 GeoTIFF (`.tif`) DEMs when building DEMs, e.g. for
  tools like QGIS. Relative paths are resolved from the `settings.yaml`
  file's directory.
- `hillshade_folder` (optional, unset by default) reserves a directory path
  for hillshade output; relative paths resolve from the `settings.yaml`
  file's directory (not yet used by the viewer).

## Build terrain meshes

Use **Build triangulation** in the sidebar for the nearest tile. The
panel names the target when multiple tiles are open. You can also build
from a tile's right-click menu in **Tile overview**, even outside
the main view. The sidebar shows progress for one build at a time.
**Number of cores** controls CPU workers for the next build and defaults
to four or the available logical core count, whichever is smaller.
Changing worker count preserves cache reuse.

YALE uses an optional C kernel for the steep-face frontier, which
accepts candidate triangles in priority order and tracks edge usage.
The first build that needs the kernel can compile it with the system C
compiler. YALE uses the Python frontier if the kernel is unavailable.
Run `./build-kernel.sh steep_faces` to compile it manually.
The triangulation worker accepts `--frontier-backend python` for
comparison on an uncached build. Both backends use the same mesh cache.

**Ctrl+F** switches the entire scene between points and faces at the same
camera pose. With faces enabled, tiles with a ready mesh draw faces and the
remaining tiles draw points. Each face uses the majority class color of its
vertices. If all three classes differ, the least frequent class in that tile
wins, with ties going to the lower class code. Point inspection continues
to use the source LAS/LAZ records.

YALE builds a Delaunay triangulation in XY using geometry. Where
identical XY positions have different elevations, it keeps the lowest
return for meshing. The mesh is a terrain surface with a single height per
XY position. Use the point view to inspect vertically stacked returns,
overhangs, and gaps.

The `triangulation` settings control how faces bridge gaps.

| Setting | Effect |
| --- | --- |
| `max_edge_length` | Caps edge length in source units. The first pass measures XYZ distance. The steep-face pass measures horizontal distance. |
| `edge_spacing_ratio` | Also caps an edge to this multiplier times the smaller spacing estimate at its two endpoints. For example, spacings of 0.25 and 0.40 with a ratio of 1.8 give a local cap of 0.45, subject to the absolute cap. |
| `spacing_neighbors` | Controls how many nearby distinct XY positions feed the median spacing estimate. See the settings comments for the distance cap used in this estimate. |

The steep-face pass can bridge a large vertical change across a small
horizontal gap if the triangle attaches to an open edge. It keeps at most
two faces per edge when adding steep faces. Blocks use a finite overlap,
so some triangles can differ near block boundaries. Restart after changing
thresholds and build the mesh again. Cache entries are specific to the
tile and its triangulation settings.

## Experimental satellite imagery

With a triangulation ready, choose **View → Google Maps satellite imagery**
(or press **Ctrl+G**). The toggle enables face view and requests imagery for
visible meshes. By default it uses the same XYZ template as the QGIS
connection, `https://mt1.google.com/vt/lyrs=s&x={x}&y={y}&z={z}`. This
endpoint works without a key, can rate-limit repeated requests (HTTP 403),
and can change independently of the documented API.

For the documented [Google Map Tiles API](https://developers.google.com/maps/documentation/tile/satellite),
choose **File → Google Maps satellite view download options**, select
**Google Map Tiles API (paid, API key)**, and enter your API key. YALE
then uses that API and shows its provider credits. API tile requests can
count toward Google Cloud billing.

- **Saved API key location:** Saving options in the dialog writes your
  selection and API key to `~/.config/lidar_viewer/satellite-options.json`
  (or `$XDG_CONFIG_HOME/lidar_viewer/satellite-options.json` when
  `XDG_CONFIG_HOME` is an absolute path). YALE creates the config
  directory with mode `0700` and writes the file with mode `0600` on Linux.
- **Environment variable option:** To avoid storing the API key on disk,
  set `GOOGLE_MAPS_TILE_API_KEY` before launching YALE. When set,
  `GOOGLE_MAPS_TILE_API_KEY` takes precedence over any saved key (and
  defaults the satellite provider to the Google Map Tiles API if no method
  has been saved).

YALE layers a full-tile base mosaic with finer distance-based zoom
patches (up to zoom 21) near the camera's focus point, requesting at most
16 image tiles per layer. Decoded tiles are cached in memory up to
`satellite_cache_tile_distances` tile-edge lengths from the camera
(configured in [settings.yaml](settings.yaml), default `10`) and
strictly respect HTTP response caching headers (`Cache-Control`, `Age`,
`Expires`, and `Pragma`). Tiles without usable imagery keep their
classification colors.

## Files, caches, and disk space

The open folder holds the LAS/LAZ originals. YALE stores derived files
under `.cache/full-resolution/` inside it, so the default path is
`default_project/.cache/full-resolution/`. Use `--cache-dir /path/to/cache`
to override that location at startup.

| Cache file | Contents |
| --- | --- |
| `<tile-key>.bin` | Source-order vertices with a small header. Each point takes 16 bytes. |
| `<tile-key>.grid-v1.bin` and `.grid-v1.npz` | Spatially ordered vertices and the block index used for visibility checks. Each spatial vertex takes another 16 bytes. |
| `<tile-key>.grid-v1.rows` | Mapping back to the original LAS/LAZ record. It typically takes four bytes per point. |
| `<tile-key>.grid-v1.mesh-v4-<settings-key>.bin` and matching `.npz` | Triangle indices and their spatial index. These exist after a mesh build. |

For 40.9 million points, the two vertex files and source-record mapping
together take about 1.47 GB before mesh files. The cache names are hashes.
Moving or replacing a source file can produce a new set of entries.
To reclaim space, close YALE and remove the cache files for the unused
tile or the entire cache directory. YALE rebuilds them from LAS/LAZ
when needed. Keep the source files and any local labels you care about.

## Benchmarks and tests

```sh
pixi run --locked yale -- /path/to/tile.laz --prepare-only
pixi run --locked yale -- /path/to/tile.laz --benchmark 30
pixi run --locked yale -- /path/to/tile.laz --offscreen --benchmark 5
pixi run --locked test-viewer
```

`--prepare-only` and the benchmark modes take a LAS/LAZ file path.
`--prepare-only` builds or verifies the source and spatial caches without
opening a window. The standard benchmark opens a Qt window, verifies the
first draw, and times full-resolution orbit draws at fitted and close-up
distances. It reports the renderer, vertices submitted, preparation and
upload times, frame timings, and peak process memory. Timing includes GPU
synchronization and excludes window presentation. Peak process memory
measures RSS. Use the live sidebar FPS readout to assess presented frames.
An offscreen benchmark uses SDL2, and `llvmpipe` identifies software rendering.

The multi-tile benchmark measures catalog selection and overview repaint
with 4, 76, and 512 tile outlines. It generates temporary LAS/LAZ fixtures,
measures one and four resident tiles, and checks that point buffers and
the initial tile's memory mappings are released when the camera leaves.
It also times the first approach and the warm revisit to the same corner.

```sh
pixi run --locked python -m yale.benchmark_multitile --frames 35 --points-per-tile 300000
```

Use `--catalog-only` to skip OpenGL and tile generation. The full run uses
an SDL2 offscreen context and measures no window presentation. The reported
point-buffer size is calculated from vertex counts. Process RSS includes
the benchmark and any software rendering allocations.

The test command runs the viewer's unit tests. To run the full suite
manually, use an environment with PDAL, NumPy, PyYAML, and SciPy and run
`PYTHONPATH=src python -m unittest discover -s tests` from the repository root.
In a split setup, use `PYTHONPATH=src python -m unittest tests.test_triangulation`
to run the mesh tests in the desktop environment with SciPy.
