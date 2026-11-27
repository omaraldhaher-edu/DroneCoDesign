# Bench-informed hardware catalog

`task2drone.bench.bench_catalog()` adds 27 selections: three exact motor/prop
pairs × three batteries × three estimated frames. Existing synthetic fixtures
remain available. Source snapshot: **2026-11-27**. `bench_manifest()` exports every
source URL, raw point, price and assumption; studies save `catalog_sources.json`.
Runtime evaluation does not contact the internet.

## Manufacturer records

Motor mass excludes leads. Thrust/current values below are manufacturer **static
bench** measurements at **25.2 V**, not measurements from this simulator or a
flight test. Each listed prop is tied to its tested motor variant.

| Motor + tested prop | Motor mass | Bench thrust / current points (gf / A) | Motor price |
|---|---:|---|---:|
| ECO II 2207 1700KV + HQ 5.5×4×3 | 33.4 g | 300/2.6, 500/4.9, 700/7.9, 1980/35.8 | $12.99 |
| ECO II 2207 1900KV + DALPROP Cyclone 5046 | 33.6 g | 300/2.8, 500/5.5, 700/8.9, 2020/40.6 | $12.99 |
| ECO II 2807 1300KV + HQ 7×4×3 | 47.6 g | 300/2.2, 500/4.2, 700/6.5, 900/9.4, 1100/13.4, 2640/51.2 | $19.49 |

Primary test charts: [1700KV](https://cdn.shopify.com/s/files/1/0469/7358/3518/files/1-ECOII2207-1700KV_25.2V_V1.0_-01.jpg?v=1602852086),
[1900KV](https://cdn.shopify.com/s/files/1/0469/7358/3518/files/2-ECOII2207-1900KV_25.2V_V1.0_-01.jpg?v=1602852086),
[2807 1300KV](https://cdn.shopify.com/s/files/1/0469/7358/3518/files/7-ECOII-2807-1300KV_25.2V_V1.0_-03.jpg?v=1602852152).
Motor mass/specs: [EMAX 2207](https://shop.emaxmodel.com/products/emax-eco-ii-series-2207-3-6s-1700kv-1900kv-2400kv-brushless-motor-for-rc-drone-fpv-racing).
US price/spec snapshots: [2207](https://shop.emax-usa.com/products/eco-ii-2207-brushless-motor-1700kv-1900kv-2400kv),
[2807](https://shop.emax-usa.com/products/eco-ii-2807-brushless-motor-1300kv-1500kv-1700kv).

| Battery / exact SKU | Nominal | Capacity | Mass | Manufacturer C rating | Derived Wh / cell-rating current | Regular price |
|---|---:|---:|---:|---:|---:|---:|
| Tattu R-Line 4.0 / TAA10506S13X6 | 22.2 V | 1.05 Ah | 180 ±20 g | 130 C | 23.31 Wh / 136.5 A | $33.99 |
| Tattu R-Line 6.0 ST / TAA13006S16ST | 22.2 V | 1.30 Ah | 203 ±5 g | 160 C | 28.86 Wh / 208 A | $35.99 |
| Tattu R-Line 5.0 / TAA22006S15X6 | 22.2 V | 2.20 Ah | 346 ±20 g | 150 C | 48.84 Wh / 330 A | $45.99 |

Primary sources: [1050 pack](https://www.genstattu.com/ta-rl4-130c-1050-6s1p),
[1300 ST dimensions/mass](https://genstattu.com/blog/the-allnew-tattu-rline-version-6-0-a-bold-leap-in-fpv-battery-evolution/),
[1300 ST specifications/price](https://www.genstattu.com/tattu-r-line-version-6-0-batteries/),
[2200 pack](https://genstattu.com/tattu-r-line-version-5-0-2200mah-6s-150c-22-2v-lipo-battery-pack-with-xt60-plug/).
The 1300 record uses the ST version, not the more expensive LE version. The 2200
record uses the 150C v5 pack, not the older 95C pack with a different mass.
Prices use the displayed regular price rather than promotional discounts and
exclude tax/shipping. Availability is not part of feasibility.

## Derived electrical model

All three packs are 6S. Approximate their operation at a fixed nominal 22.2 V:

```text
r = 22.2 / 25.2
T_nominal = (bench_thrust_g / 1000) × 9.80665 × r²
P_nominal = 25.2 × bench_current_A × r³
```

The scaling assumes RPM proportional to voltage and usual propeller similarity
relations; it is an engineering approximation, not another manufacturer test.
Use piecewise-linear power versus thrust through the scaled points and an
assumed zero-thrust/zero-power point. Power adds separately across the four
actual filtered actuator thrusts, plus 8 W avionics. Sparse high-throttle samples
and the zero-point extrapolation limit accuracy. Motor/ESC losses at idle are
not independently modeled. Do not extrapolate above the final sample.

Battery energy = capacity × nominal voltage. The nominal cell current bound =
capacity × labeled C rating. **This is not a verified pack/connector/harness
rating.** The manufacturer's 2200 page explicitly distinguishes cell C-rating
from actual pack capability. No burst rating is used. The existing conservative
static check rejects a vehicle if all four modeled peak powers plus avionics
exceed nominal voltage × this bound. It does not derate thrust or model sag.
For example, the 7-inch pair is rejected with the 1050 pack but passes that check
with the 1300 pack. These are model results, not electrical build certification.

## Explicit assembly assumptions

- Per rotor: add 12 g for ESC/leads, estimated ESC cost $7.50; add estimated prop
  mass/cost 6 g/$1.50 for the smaller pairs, 10 g/$2.50 for the 7-inch pair.
- Estimated frames: center-to-rotor arm lengths 105/120/150 mm, masses
  100/140/200 g, prices $45/$60/$80. These names describe rough size classes,
  not manufacturer fit guarantees. The 5.5-inch pair fits the smallest modeled
  frame; 7-inch props require the largest.
- Fixed avionics: 120 g, 8 W, $40. Four propulsion units count in mass and cost.
- Inertia uses the existing approximate central lump/point-motor builder.
  Payload is centered passive mass. Prop drag, motor lag and yaw torque remain
  Alan's uncalibrated model assumptions. Component mounting, ESC selection,
  connector heating, thermal duration, ageing, sag and flight-data calibration
  remain outstanding.

Consequently this is a **bench-informed simulation catalog**, with measured,
derived and estimated quantities kept distinct. It is not a fully specified BOM
ready to manufacture or evidence of real endurance/performance.

## Model identity and porting

`SyntheticCatalog` is the legacy shared catalog container name. Its optional
`vehicle_model_version` defaults to the old synthetic fixture version. The bench
factory supplies `manufacturer-static-v1:<SHA256 of manifest>`, which flows into
the resolved vehicle, request hash/cache, result provenance and replay.
The adapter resolves the corresponding immutable static curves and verifies
nominal voltage and thrust/power peaks. Unknown versions and bench pairs with
synthetic labels are rejected before physics. Synthetic request bytes remain
unchanged because the added field lives in the catalog, not the wire request.

Porting question for the inner team: agree on an explicit curve-bearing vehicle
schema rather than depending on this versioned dataset registry. Until then,
an external adapter must install the exact bench profile or reject it. Preserve
archived profiles when updating the dataset so old bench artifacts remain usable.

Run checks: `python -m pytest tests/test_bench.py tests/test_tracks.py -q`.
