# Terrain point-cloud viewer

## Purpose and scope

Terrain is a native Linux viewer for full-resolution USGS aerial LiDAR
(`LAS` / `LAZ`). It supports local tile cataloging, multi-tile scenes,
classification filtering, point picking, optional Google Maps satellite
overlays, CPU terrain meshing, and free or AWS Requester Pays USGS
downloads.

- Preserve original `LAS` / `LAZ` returns. Survey classifications such as
  ground, vegetation, and snow are useful optional features and viewer
  filters, but they can be wrong. Terrain meshing uses geometry and
  colors the result from the classes afterward.
- Cross-platform support is desirable, and Linux-only implementation
  choices are welcome when they materially improve speed, simplicity, or
  reliability. Linux is the supported environment today.
- Keep inspection responsive with full-resolution tiles. Spatial
  culling saves work while preserving all points that can contribute to
  the view. Test close-up interaction and tile transitions as well as
  the fitted view when changing navigation, cache layout, or rendering.

## Repository map

| Path | Responsibility |
| --- | --- |
| [README.md](README.md) | User guide: installation, controls, satellite overlays, AWS downloads, configuration, caches, and benchmarks. |
| [pixi.toml](pixi.toml), [pixi.lock](pixi.lock), [pyproject.toml](pyproject.toml) | Package metadata, tasks, and reproducible Linux Pixi environment (`PYTHONPATH` points to `src/`). |
| [settings.yaml](settings.yaml), [src/terrain/viewer_config.py](src/terrain/viewer_config.py) | User settings and validation. Qt shortcut validation and display labels live in `ViewerSettings` in `src/terrain/qt_viewer.py`. |
| [src/terrain/__main__.py](src/terrain/__main__.py), [src/terrain/native_viewer.py](src/terrain/native_viewer.py) | CLI (`python -m terrain`), perspective `Camera`, OpenGL `Renderer` and shaders, point and face buffers, benchmark, and SDL2 offscreen setup. |
| [src/terrain/qt_viewer.py](src/terrain/qt_viewer.py) | Qt window, viewport, controls, tile catalog, neighbor loading, context menus, sidebar, and worker orchestration. Supports PyQt6 and PySide6. |
| [src/terrain/las_header.py](src/terrain/las_header.py), [src/terrain/tile_worker.py](src/terrain/tile_worker.py) | `LAS` header and path handling. The PDAL worker catalogs headers and CRS, prepares tiles, and reads individual source records. |
| [src/terrain/full_resolution.py](src/terrain/full_resolution.py), [src/terrain/spatial_tiles.py](src/terrain/spatial_tiles.py) | PDAL streaming, versioned packed 16-byte vertices, 32 × 32 spatial ordering, block bounds, culling, and source-row indices. |
| [src/terrain/tile_scene.py](src/terrain/tile_scene.py), [src/terrain/minimap.py](src/terrain/minimap.py) | Tile neighborhood, per-tile matrix translation, cross-tile picking, and frustum geometry for the overview. |
| [src/terrain/local_tiles.py](src/terrain/local_tiles.py) | SQLite index of local `LAS` / `LAZ` bounds, CRS, and file versions for lookup before remote discovery. |
| [src/terrain/coordinates.py](src/terrain/coordinates.py), [src/terrain/gps_time.py](src/terrain/gps_time.py), [src/terrain/lidar_classes.py](src/terrain/lidar_classes.py) | PROJ transformations, point picking, LAS GPS time conversion, class labels, and palettes. |
| [src/terrain/point_scan.py](src/terrain/point_scan.py), [rust_src/point_scan.rs](rust_src/point_scan.rs) | Screen-center distance scan for navigation scaling, using the compiled Rust kernel. |
| [src/terrain/triangulation.py](src/terrain/triangulation.py), [rust_src/steep_faces.rs](rust_src/steep_faces.rs) | CPU mesh worker using SciPy Delaunay and nearest-neighbor spacing. Builds and caches triangle indices and face block bounds. |
| [src/terrain/sinkholes.py](src/terrain/sinkholes.py), [src/terrain/sinkhole_colormaps.py](src/terrain/sinkhole_colormaps.py), [rust_src/fill_dem.rs](rust_src/fill_dem.rs) | Bare-earth DEM gridding, depression filling, sinkhole extraction, GeoTIFF/GeoJSON export, and QGIS integration. |
| [src/terrain/native_kernel.py](src/terrain/native_kernel.py) | Loads compiled Rust kernels (`point_scan`, `steep_faces`, `fill_dem`) built from `rust_src/` into `.cache/` by Pixi tasks. |
| [src/terrain/downloads.py](src/terrain/downloads.py), [src/terrain/aws_credentials.py](src/terrain/aws_credentials.py), [src/terrain/aws_lidar.py](src/terrain/aws_lidar.py) | Provider registry, background download worker, USGS TNMAccess client, AWS CLI credential resolution, and standard-library Requester Pays S3 backend with SigV4 and persistent SQLite usage ledger. |
| [src/terrain/satellite.py](src/terrain/satellite.py) | Google Maps satellite tile provider, HTTP cache-header handling, and distance-based mosaic/patch planning. |
| [src/terrain/benchmark_multitile.py](src/terrain/benchmark_multitile.py) | Offscreen SDL2 multi-tile benchmark for catalog selection, overview repaint, and 4-tile residency eviction. |
| [tests/](tests/) | Unit tests, including simulated HTTP download tests, fake S3 Requester Pays tests, satellite cache tests, and Qt navigation download tests. |

## Data flow and invariants

1. **Open.** Startup catalogs `LAS` / `LAZ` files from the active source
   folders (`downloads/` by default, resolved relative to this repository
   root) and opens the largest compatible CRS group. A CLI file path
   opens that file explicitly. Multi-select uses a worker to read headers
   and CRS metadata before decoding points. The first readable compatible
   file establishes the scene origin and initial view. A multi-tile
   scene requires matching horizontal and vertical CRS metadata; there
   is no reprojection during tile loading.
2. **Prepare.** `tile_worker` streams `LAS` / `LAZ` into a source-order
   cache of 16-byte GPU-ready vertices, then orders a second copy by XY
   grid block. It sends JSON lines with progress or a result to Qt's
   `TileLoader`. Keep preparation and source-record reads outside the Qt
   event loop. The default cache is `downloads/.cache/full-resolution/`.
   Cache keys identify the resolved source path, size, modification
   time, and schema version.
3. **Draw.** `TerrainViewport` uploads a tile's spatially ordered
   vertices into a VBO and shares the depth buffer across the tiles
   drawn in a frame. Each tile stores coordinates relative to its own
   origin; scene offsets translate those coordinates before projection.
   With multiple tiles, a neighborhood centered on the vantage limits
   residency to four tiles and rendering is clipped to one tile width
   horizontally. Frustum and range culling skip blocks. Neighbor
   preparation is lazy. Closing or evicting a tile releases its GPU
   resources, and closing the original tile keeps the scene frame while
   other tiles remain.
4. **Pick and inspect.** `PointPicker` uses the same block bounds,
   projection, and visibility constraints as the point renderer.
   `ScenePicker` compares hits across resident tiles. Source-row indices
   map reordered vertices back to the original `LAS` / `LAZ` record so
   inspection retains precise XYZ and extra fields. WGS 84 coordinates
   are displayed and copied latitude first; elevation stays in source
   units. Keep tile-local points, the scene origin, and projected CRS
   coordinates distinct.
5. **Triangulate.** The mesh worker operates on one tile's spatially
   ordered vertices and indexes back into that same order. It runs
   overlapping block Delaunay in XY and keeps the lowest return at
   duplicate XY positions. The first pass applies edge limits in 3D.
   The steep-face pass applies the limits in XY and grows from edges
   shared by exactly one face, with an edge capacity of two. Face
   generation is independent of class; rendering applies the majority
   class, or the rarest class in the tile when all three differ. Reuse
   depends on the source cache, mesh format version, and normalized mesh
   settings. The global faces toggle renders each ready tile's own mesh
   and keeps other tiles in point mode.
6. **Navigate.** The scene uses a fixed 90° horizontal field of view.
   Movement changes camera position or angles. Translation scales with
   distance to a center return, preferring the nearest return to the
   vantage within the configured screen-center radius. The overview's
   **Jump to tile** uses the same top-view fit as the keyboard shortcut
   for the clicked tile's bounds.

## Working environment and verification

Run these commands from this repository root:

```sh
pixi install --locked
pixi run --locked test-viewer
pixi run --locked terrain -- --help
```

- Qt owns the normal desktop OpenGL context. SDL2 is used by the
  `--offscreen --benchmark` path and `benchmark_multitile.py`.
- Use a real desktop context to validate Qt presentation and
  interaction speed. Use the SDL2 benchmark to check renderer behavior
  without a desktop. Rendering and mesh generation are separate
  measurements, and software OpenGL (`llvmpipe`) results should be
  identified as such.

## Downloads, AWS, and satellite invariants

- The download dialog populates its method dropdown from the provider
  registry (`PROVIDERS` in `downloads.py`). Providers accept WGS 84
  bounding boxes, return tile metadata, and download selected tiles to a
  chosen directory with a progress callback.
- `NavigationDownloads` uses the same worker when the camera moves
  outside the scene's tile bounds (or on **Jump to point**), after
  checking the local tile index through `tile_worker`. The local index
  stores source bounds and uses the scene's horizontal and vertical CRS
  to compare projected coordinates. It appends compatible tiles to the
  existing scene after confirmation, using the usual neighbor loader for
  GPU residency.
- The free TNMAccess provider needs no credentials. The Requester Pays
  provider uses the same catalog for spatial queries and supports exact
  object keys independently of that catalog. It calls the S3 backend
  only after approval. Keep the approved size check before `GET` and
  reserve budget before every signed request.
- The AWS panel in Download options uses the AWS CLI for console or
  Identity Center browser sign-in (`browser_command` refuses AWS config
  or cache paths inside the Terrain repository). Only the selected
  profile name is stored by Terrain. Resolve credentials on demand and
  keep them in worker memory; the credential check worker reports the
  source and expiration only.
- For AWS tests, use the fake opener in `tests/test_aws_lidar.py` and
  `tests/test_requester_pays.py` to verify request signing,
  reservations, and downloads. Keep credentials out of logs and
  persistent state, preserve reserve-before-request accounting (including
  failed or interrupted requests), and use temporary `XDG_CONFIG_HOME`
  directories in tests.
- Local `LAS` / `LAZ` files, derived caches, compiled `.cache/*.so`
  kernels, and user data belong outside version control.
