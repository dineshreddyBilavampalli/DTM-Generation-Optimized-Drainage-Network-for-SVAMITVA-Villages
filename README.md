# DTM Generation & Optimized Drainage Network for SVAMITVA Villages

> AI/ML Hackathon, Ministry of Panchayati Raj (MoPR), Government of India
> Organised by the Geospatial Intelligence & Applications Laboratory, IIT Tirupati Navavishkar I-Hub Foundation, with IIT Tirupati and the National Informatics Centre (NIC).

![Drainage network example](64334_2H__REFLIGHT__POINT_CLOUD_DTM_drainage.png)

| | |
|---|---|
| **Goal** | Build a bare-earth DTM from drone LiDAR point clouds, then design an optimised drainage network and flag waterlogging risk |
| **Input** | Raw `.las` / `.laz` LiDAR point clouds of village (abadi) areas |
| **Core technique** | CSF ground filtering, then a PointNet-style regression network (TerrainNet) to predict ground elevation, then D8 hydrology with `pysheds` |
| **Output** | DTM GeoTIFF + drainage-network and waterlogging GeoJSON + preview PNG, per village |
| **Study areas** | 6 villages across Rajasthan, Punjab and Gujarat |
| **Reference code** | [IIT-Tirupati-Hackathon](https://github.com/ravidaliparthy/IIT-Tirupati-Hackathon) (`DTM_Multi_Train.ipynb`, `DTM2OptimizedDrainageSystem.ipynb`) |

## Table of contents
1. [Background](#1-background)
2. [The problem in plain terms](#2-the-problem-in-plain-terms)
3. [Repository contents](#3-repository-contents)
4. [Stage A: Point cloud to DTM](#4-stage-a-point-cloud-to-dtm)
5. [Stage B: DTM to drainage network](#5-stage-b-dtm-to-drainage-network)
6. [Output data guide](#6-output-data-guide)
7. [Results summary](#7-results-summary)
8. [Getting started](#8-getting-started)
9. [Known limitations](#9-known-limitations)
10. [Glossary](#10-glossary)
11. [Tech stack](#11-tech-stack)
12. [Acknowledgements and license](#12-acknowledgements-and-license)

---

## 1. Background

**SVAMITVA** (Survey of Villages Abadi and Mapping with Improvised Technology in Village Areas) is a Government of India scheme that uses drones to survey the inhabited (abadi) areas of rural villages. Each flight produces an orthophoto and, for some villages, a **LiDAR point cloud**: millions of 3D points (x, y, z plus intensity and return number) that capture both the ground and everything on it (buildings, trees, poles).

On its own, that raw data does not tell a Panchayat where rainwater will flow or collect. Turning it into planning information has traditionally meant manual work by GIS technicians, village by village, which does not scale to the 600,000+ villages the scheme aims to cover.

## 2. The problem in plain terms

> *"Given a raw LiDAR scan of a village, can we recover the true shape of the bare ground, and then tell where rainwater will flow or pool?"*

A raw scan records the height of whatever the laser hits first: roofs, treetops, wires and ground. For water-flow analysis only the **bare-earth** surface matters. So the work has two parts:

- **Stage A (AI):** predict ground elevation at every location, ignoring buildings and trees.
- **Stage B (hydrology):** trace drainage paths and flag waterlogging risk on that clean terrain.

## 3. Repository contents

This folder holds the **inputs to Stage B and its outputs** for six villages. Each village has three files with a shared prefix:

| File | Role | Description |
|---|---|---|
| `<VILLAGE>_DTM.tif` | Input to Stage B | Single-band elevation raster (float32, metres, about 1 m cells, EPSG:32643) |
| `<VILLAGE>_drainage.geojson` | Output | One point per classified drainage cell, with a `type` attribute |
| `<VILLAGE>_drainage.png` | Output | Preview map: greyscale terrain with drainage overlay |

```
.
├── README.md
├── <VILLAGE>_DTM.tif            x 6
├── <VILLAGE>_drainage.geojson   x 6
└── <VILLAGE>_drainage.png       x 6
```

### The six villages

| Village (file prefix) | State | DTM size (px) | Elevation range (m) |
|---|---|---|---|
| `64334_2H__REFLIGHT__POINT_CLOUD_DTM` | Rajasthan | 979 x 913 | 122.9 to 129.9 |
| `67169_5NKR_CHAKHIRASINGH_DTM` | Rajasthan | 911 x 997 | 137.4 to 151.6 |
| `DEVDI_POINT_CLOUD__511671__DTM` | Gujarat | 1101 x 903 | -26.7 to -8.5 |
| `DHUNDA_FATEHGARH_SAHIB_32619_DTM` | Punjab | 625 x 1124 | 219.6 to 231.9 |
| `Dhal_Hoshiarpur_31235_DTM` | Punjab | 573 x 621 | 215.7 to 219.8 |
| `KHAPRETA_510206_DTM` | Gujarat | 808 x 826 | 123.7 to 148.4 |

**KHAPRETA** (Gujarat) was kept out of TerrainNet training and used only as the held-out generalisation test.

## 4. Stage A: Point cloud to DTM

Notebook: `DTM_Multi_Train.ipynb`

1. **Load and sample.** Raw scans hold about 9.8 to 23.4 million points. A stratified spatial-bin sampler reduces each village to 400,000 points while keeping even coverage of the whole footprint.
2. **Ground classification (CSF).** The Cloth Simulation Filter flips the cloud upside down and drapes a virtual cloth over it. Points the cloth rests on are labelled ground; the rest (buildings, vegetation) are non-ground.
3. **Terrain roughness weighting.** A reference DTM is smoothed with a 5x5 filter and compared with the raw surface. Noisy areas are down-weighted in training (reliable 1.0, moderate 0.5, noisy 0.1).
4. **Feature extraction.** Each point gets a 20-dimensional vector: XYZ (raw, centred, normalised), neighbourhood statistics from its 20 nearest neighbours (mean, std and min height, height above local mean and minimum), CSF label, intensity, colour and return number where available.
5. **Blocking.** Points are grouped into overlapping 10 m x 10 m blocks (50% overlap, at least 64 points) and target elevations are z-score normalised per block, so the model learns relative terrain shape rather than absolute height.
6. **TerrainNet (PointNet-style).** Three branches are concatenated and passed through fully connected layers to give one elevation per point:
   - a **point branch** encoding each point independently,
   - a **global branch** pooling max, mean and standard deviation for block context,
   - a **neighbour branch** applying 2D convolutions to each point's k-nearest-neighbour patch.
7. **Loss.** A weighted Huber loss plus a gradient-consistency term that keeps predicted elevation differences between neighbours close to the real ones, so the surface stays smooth.
8. **Optimisation.** AdamW with OneCycleLR for the first 70% of epochs, then SGD (Nesterov) with cosine annealing for the last 30%.
9. **Augmentation.** Random rotation about Z, small elevation jitter, and random point dropout and resampling.
10. **Multi-village training.** Joint training on villages from three states so the model generalises, with KHAPRETA held out.

## 5. Stage B: DTM to drainage network

Notebook: `DTM2OptimizedDrainageSystem.ipynb`. Takes any bare-earth GeoTIFF and runs `pysheds`.

1. **Hydrological conditioning:** `fill_pits`, then `fill_depressions`, then `resolve_flats`, so water can be traced continuously instead of getting stuck in artificial pits.
2. **Flow direction and accumulation (D8):** each cell drains to its steepest downhill neighbour; accumulation counts how many upstream cells drain through each cell.
3. **Multi-tier classification** from percentiles of flow accumulation:

   | Class | Roughly | Meaning |
   |---|---|---|
   | Primary | top 1 to 2% | Main channels carrying the most water |
   | Secondary | next 2 to 3% | Channels feeding the primary lines |
   | Tertiary | next 5 to 8% | Small feeder channels |

   Two presets are included: a stricter **98/95/90** split and a looser **99/97/95** split to tune network density.
4. **Waterlogging hotspots.** A cell is flagged when all three hold: slope in the bottom 25th percentile (nearly flat), flow accumulation in the top 75th percentile (water converges), and elevation in the bottom 30th percentile (local low point).
5. **Vectorisation.** Each classified cell becomes a point geometry, exported as one GeoJSON per village.
6. **Visualisation.** A PNG per village with the normalised DTM in grey and the classes overlaid, slightly dilated so thin channels stay visible.

The batch routine loops `process_dtm()` over every `.tif` in the input folder.

## 6. Output data guide

### GeoJSON

A `FeatureCollection` of **Point** features in **EPSG:32643 (WGS 84 / UTM 43N)**. Points sit at DTM cell centres (spacing about 1 m).

```json
{ "type": "Feature",
  "properties": { "type": "Primary" },
  "geometry": { "type": "Point", "coordinates": [356.64, 645.96] } }
```

| `type` | Meaning | PNG colour |
|---|---|---|
| `Primary` | Main drainage channels | Cyan |
| `Secondary` | Feeder channels | Orange |
| `Tertiary` | Minor feeder channels | Green |
| `Waterlog` | Flat, low-lying convergence zones | Red |

### Feature counts per village

| Village | Primary | Secondary | Tertiary | Waterlog | Total |
|---|---|---|---|---|---|
| 64334_2H (REFLIGHT) | 17,883 | 26,998 | 45,282 | 9,517 | 99,680 |
| 67169_5NKR Chakhirasingh | 18,205 | 27,359 | 48,702 | none | 94,266 |
| Devdi 511671 | 19,931 | 30,114 | 50,972 | none | 101,017 |
| Dhunda, Fatehgarh Sahib | 14,061 | 21,173 | 36,362 | none | 71,596 |
| Dhal, Hoshiarpur | 7,123 | 10,721 | 18,333 | none | 36,177 |
| Khapreta 510206 | 13,355 | 20,211 | 34,789 | none | 68,355 |

### Quick start in Python

```python
import geopandas as gpd, rasterio
import matplotlib.pyplot as plt

village = "Dhal_Hoshiarpur_31235_DTM"
drain = gpd.read_file(f"{village}_drainage.geojson")
print(drain["type"].value_counts())

with rasterio.open(f"{village}_DTM.tif") as dtm:
    ext = (dtm.bounds.left, dtm.bounds.right, dtm.bounds.bottom, dtm.bounds.top)
    fig, ax = plt.subplots(figsize=(8, 8))
    ax.imshow(dtm.read(1, masked=True), cmap="Greys", extent=ext)
    for t, c in {"Primary": "cyan", "Secondary": "orange",
                 "Tertiary": "limegreen", "Waterlog": "red"}.items():
        s = drain[drain["type"] == t]
        ax.scatter(s.geometry.x, s.geometry.y, s=0.2, c=c, label=t)
    ax.legend(); plt.show()
```

In **QGIS**: add the `.tif` and the `.geojson`, then style the vector layer with *Categorized* symbology on the field `type`.

## 7. Results summary

| Metric | Value | Source |
|---|---|---|
| TerrainNet ground-elevation MAE on held-out village | about 0.117 m | KHAPRETA (Gujarat), never seen in training |
| Fraction of points classified as ground (one example run) | 65.5% | CSF on 396K sampled points |
| CPU-only DTM + drainage inference time | under 10 minutes per village | Official submission document |

The 0.117 m MAE and the timing come from the team's submission document, not from the files in this folder.

## 8. Getting started

```bash
git clone https://github.com/ravidaliparthy/IIT-Tirupati-Hackathon
cd IIT-Tirupati-Hackathon
python3 -m venv venv && source venv/bin/activate

pip install laspy lazrs cloth-simulation-filter torch scikit-learn scipy \
            rasterio pysheds geopandas shapely scikit-image matplotlib pandas numpy
```

`rasterio`, `geopandas` and `pysheds` need GDAL at the OS level first (`apt install gdal-bin libgdal-dev` on Ubuntu, `brew install gdal` on macOS).

Open `DTM_Multi_Train.ipynb` (Stage A) and then `DTM2OptimizedDrainageSystem.ipynb` (Stage B) in Jupyter or Colab and run top to bottom. Both were developed on **Google Colab** with Drive mounted, so edit the path constants near the top (`LAZ_FILES`, `DTM_FILES`, `INPUT_DIR`, `OUTPUT_DIR`) before running on your own data.

## 9. Known limitations

- **Local coordinates in one village:** the `64334_2H (REFLIGHT)` DTM and GeoJSON have coordinates near (0, 0) instead of real UTM values. Georeference them before overlaying on a basemap.
- **Negative elevations in Devdi:** about -26.7 to -8.5 m suggests a local or relative height datum. Confirm the datum before using absolute heights.
- **Waterlogging appears in one output only:** the pipeline defines a `Waterlog` class, but only the 64334_2H file contains such points. Re-check the other villages if waterlogging maps are expected.
- **Very flat terrain** (for example Dhal, Hoshiarpur, about 4 m of relief) makes drainage sensitive to small elevation errors.
- **Diagonal straight-line patterns** in some previews are a known side effect of D8 on flat or filled areas, not real channels.
- **Per-cell classes:** the point layers label cells, not connected stream lines.

## 10. Glossary

| Term | Meaning |
|---|---|
| Orthophoto | Aerial photo corrected so pixel positions match true ground positions |
| DSM | Elevation model of the top surface, including roofs and trees |
| DTM | Elevation model of the bare ground only |
| Point cloud | Unordered set of 3D points captured by a LiDAR scanner |
| CSF | Cloth Simulation Filter, which separates ground from non-ground points |
| D8 | Flow method sending each cell's water to its steepest downhill neighbour of 8 |
| Flow accumulation | Number of upstream cells draining through a cell; high values mark channels |
| MAE | Mean Absolute Error, the average size of the prediction error |
| Huber loss | Regression loss that is less sensitive to outliers than squared error |
| GeoJSON | Open vector format readable by QGIS, ArcGIS and web maps |

## 11. Tech stack

| Layer | Tools |
|---|---|
| Deep learning | PyTorch |
| Point cloud processing | laspy / lazrs, Cloth Simulation Filter |
| Hydrology | pysheds |
| Geospatial I/O | rasterio, GDAL, geopandas, shapely |
| Classical ML | scikit-learn (KDTree), scipy, scikit-image |
| Visualisation | Matplotlib |
| Compute | Google Colab |

All tools are open source, so no proprietary GIS licence is needed.

## 12. Acknowledgements and license

- Ministry of Panchayati Raj (MoPR), Government of India, organiser and owner of the SVAMITVA scheme.
- IIT Tirupati Navavishkar I-Hub Foundation, IIIT Tirupati and NIC, hackathon partners.
- SVAMITVA field survey teams, for the drone and LiDAR data.

No license file accompanies this submission. Add a `LICENSE` (MIT or Apache-2.0 are common) before treating it as open for reuse.
