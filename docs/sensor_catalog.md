# Cave sensor and compute catalog

The cave simulator can combine any of six sensor bundles with either onboard compute tier.
Each bundle has a ranging sensor and may add a passive longwave infrared camera for inspection.
The catalog uses representative devices and engineering allowances for the installed mass, cost,
and battery draw.

## Sensor device data

| ID | Device | Mass | Device power | Horizontal × vertical FOV | Simulation window | Stream | Modeled samples/frame | Estimated cost |
| --- | --- | ---: | ---: | --- | --- | --- | ---: | ---: |
| `c1` | SLAMTEC RPLIDAR C1 | 110 g | 1.15 W | 360° × single plane | 0.05–6 m | 5,000 returns/s at 10 Hz typical | 96 | $99 |
| `mid360` | Livox MID-360 | 265 g | 6.5 W average | 360° × −7° to +52° elevation | 0.20–40 m | 200,000 first returns/s at 10 Hz typical | 288 | $649 |
| `d455` | RealSense D455 | 116 g | 3.5 W USB budget | 87° × 58° | 0.60–6 m | 1280 × 720 depth at 30 Hz | 192 | $419 |
| `lepton35` | Teledyne FLIR Lepton 3.5 | 0.9 g bare core | 0.15 W operating | 57° × 44.3° estimated | 6 m observation cap | 160 × 120 thermal at 8.6 Hz | 192 | $164 |

- **C1.** The model uses SLAMTEC’s 10%-reflectivity reach of 6 m. SLAMTEC lists
  12 m at 70% reflectivity, ±30 mm range accuracy, and a 230 mA typical operating
  current on 5 V. The scan is idealized as a plane with a 30 mm noise scale.
  [Measurement specs](https://www.slamtec.com/en/c1/spec),
  [mass](https://www.slamtec.com/en/products),
  [C1 datasheet v1.1, p. 13](https://bucket-download.slamtec.com/2d4664be9f9f5c748f3b608f2cf1862962b168eb/SLAMTEC_rplidar_datasheet_C1_v1.1_en.pdf)
- **MID-360.** Livox lists 40 m reach at 10% reflectivity and 70 m at 80%. Returns
  between 0.10 m and 0.20 m carry a precision caveat. The model starts at 0.20 m,
  uses 20 mm as its noise scale, and approximates the scan with subsampled rays.
  [Livox specifications](https://www.livoxtech.com/mid-360/specs)
- **D455.** The model uses the recommended 0.60–6 m window and an enabled infrared
  projector for active stereo in low visible light. It uses a 40 mm noise scale
  and a supply allowance derived from the D4 board’s nominal 5 V and 700 mA
  maximum. This power value represents a budget for the peripheral stream.
  [Product specs](https://www.realsenseai.com/products/450-series/),
  [D400 datasheet, §§3.7–3.8 and 4.3](https://www.realsenseai.com/wp-content/uploads/2026/03/RealSense-D400-Series-Datasheet-Mar-2026.pdf),
  [RealSense support mass response](https://support.realsenseai.com/hc/en-us/community/posts/19069743039891-Weight-of-Depth-Cameras)
- **Lepton 3.5.** Passive thermal samples describe apparent scene temperature and
  support contrast-based inspection. Metric mapping uses the paired ranging
  device. The 6 m cap is a simulation assumption for the modeled inspection
  target. The vertical FOV uses a rectangular pinhole approximation with the
  57° horizontal FOV and 4:3 resolution. The module has a brief 650 mW shutter
  event. Energy accounting uses its 150 mW operating value.
  [Lepton 3.5 model 500-0771-01](https://oem.flir.com/products/lepton/?model=500-0771-01)

The real stream sizes describe device output. Modeled ray and pixel counts describe the reduced
stream processed in simulation. The range window, noise, geometry, and subsampling approximate
sensor behavior without hardware-in-the-loop or calibration data. Uniform reflectivity and constant
noise scales simplify surface and distance effects. Lidar and projected stereo use active illumination.

## Installed bundles and compute

| Bundle ID | Installed mass | Battery draw | Estimated cost |
| --- | ---: | ---: | ---: |
| `lidar_2d` | 128.0 g | 1.278 W | $117 |
| `lidar_2d_thermal` | 140.9 g | 1.667 W | $321 |
| `lidar_3d` | 300.0 g | 7.222 W | $684 |
| `lidar_3d_thermal` | 312.9 g | 7.611 W | $888 |
| `depth` | 136.0 g | 3.889 W | $437 |
| `depth_thermal` | 148.9 g | 4.278 W | $641 |

Installation adds 18 g/$18 for the C1, 35 g/$35 for the MID-360, 20 g/$18 for the
D455, and 12 g/$40 for the Lepton socket, carrier and related hardware. The Lepton
carrier adds 0.20 W. The input power estimate divides total regulated power by 0.90.
These allowances cover mounts, data leads and power conversion. They assume the
required serial, Ethernet, USB and thermal interfaces are available. Transient
power and physical integration remain unverified. All prices are study inputs in
USD before tax and shipping.

| Compute ID | Installed mass | Battery draw | Estimated cost | Base latency | Service rate |
| --- | ---: | ---: | ---: | ---: | ---: |
| `lightweight` | 65 g | 5 W | $85 | 25 ms | 10,000 modeled samples/s |
| `fast` | 145 g | 14 W | $260 | 10 ms | 40,000 modeled samples/s |

Both compute options represent generic onboard tiers with estimated electronics,
cooling and conversion allowances. The latency and service rate apply to the
reduced stream and represent assumptions about processing capacity. Add the
selected compute tier’s mass, power and cost to the installed sensor total.

## Reproducibility

`task2drone.sensors.catalog_payload()` returns the JSON-compatible records,
references, and assembly assumptions. `catalog_hash()` returns their SHA-256 over
sorted-key compact JSON so evaluations can pin the exact catalog revision.
