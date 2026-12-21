"""Tables from the tile sweeps of model problem 1 (mp1_tile_sweep)."""
import os
import json

import numpy as np
import pandas as pd

import mp1_tile_sweep as SW


def load_sweeps(names=("P1", "P2", "P3", "P4", "P5")):
    np.seterr(divide="ignore", invalid="ignore")
    """One row per case (region-wide errors) and one row per tile of every case."""
    cases, tiles, maps = [], [], {}
    for nm in names:
        f = os.path.join(SW.CT, f"sweep_{nm}.npz")
        if not os.path.exists(f):
            continue
        z = np.load(f)
        for d in json.loads(str(z["summary"])):
            tg, tv = z[d["name"] + "__tile_geom"], z[d["name"] + "__tile_vals"]
            tw = z[d["name"] + "__tile_eu_w"]
            s = lambda k: np.float64(np.sum(d[k]))
            d["n_int"], d["n_wall"] = np.float64(d["n_int"]), np.float64(d["n_wall"])
            r = dict(job=nm, name=d["name"], family=d["family"], tiling=d["tiling"], kind=d["kind"], direct=d["direct"],
                     n_tiles=len(tg), n_int=float(d["n_int"]), n_wall=float(d["n_wall"]),
                     wall_per_area=float(tg[:, 5].sum() / tg[:, 4].sum()),
                     Eu_int=np.sqrt(s("eu_int_w") / s("nu_int_w")), Eu_wall=np.sqrt(s("eu_wall_w") / s("nu_wall_w")),
                     Ea_int=np.sqrt(s("ea_int_w") / s("na_int_w")), Ea_wall=np.sqrt(s("ea_wall_w") / s("na_wall_w")),
                     Ev_int=np.sqrt(np.float64(d["ev_int"]) / d["nv_int"]), Ev_wall=np.sqrt(np.float64(d["ev_wall"]) / d["nv_wall"]),
                     rho_u=np.sqrt((s("eu_int_w") / d["n_int"]) / (s("eu_wall_w") / d["n_wall"])),
                     rho_a=np.sqrt((s("ea_int_w") / d["n_int"]) / (s("ea_wall_w") / d["n_wall"])),
                     pgv_med=d["surface"]["pgv"][0], pgv_p95=d["surface"]["pgv"][1], pgv_max=d["surface"]["pgv"][2],
                     pga_med=d["surface"]["pga"][0], pga_p95=d["surface"]["pga"][1], pga_max=d["surface"]["pga"][2],
                     psa_med=d["surface"]["psa"][0], psa_p95=d["surface"]["psa"][1], psa_max=d["surface"]["psa"][2])
            for w in range(len(d["eu_int_w"])):
                r[f"Eu_int_w{w}"] = np.sqrt(d["eu_int_w"][w] / max(d["nu_int_w"][w], 1e-300))
                r[f"eu_int_abs_w{w}"] = d["eu_int_w"][w]
                r[f"eu_wall_abs_w{w}"] = d["eu_wall_w"][w]
            cases.append(r)
            for i in range(len(tg)):
                tiles.append(dict(name=d["name"], family=d["family"], tiling=d["tiling"], kind=d["kind"],
                                  r0=int(tg[i, 0]), r1=int(tg[i, 1]), c0=int(tg[i, 2]), c1=int(tg[i, 3]),
                                  area=tg[i, 4], perimeter=tg[i, 5], eu_int=tv[i, 0], nu_int=tv[i, 1], ea_int=tv[i, 2], na_int=tv[i, 3],
                                  eu_wall=tv[i, 4], nu_wall=tv[i, 5], ea_wall=tv[i, 6], na_wall=tv[i, 7],
                                  n_int=tv[i, 8], n_wall=tv[i, 9], vs_harm=tv[i, 10], vs_min=tv[i, 11]))
            maps[d["name"]] = (z[d["name"] + "__map_eu"], z[d["name"] + "__map_ea"])
        maps["nu"], maps["na"] = z["map_nu"], z["map_na"]
    return pd.DataFrame(cases), pd.DataFrame(tiles), maps
