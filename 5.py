"""
simulate_requests.py - Kazakhtelecom home-internet connection requests, 2025 (SIMULATED)

Request-level data of Kazakhtelecom is not public, so this file builds an
analog dataset. Real anchors (links in data_note.pdf):

  * 1.9 mln fixed-internet subscribers; 61.8% share of fixed internet
      (BES.media 2026; Digital Business 22 Aug 2025)
  * Delays in new residential complexes come from access permits, building
    features and cable routing; some developers / building managers let in
    only selected operators; Art. 29 "On Communications" (equal access) is
    "not always followed"  (Kazakhtelecom to Digital Business, 4 Feb 2025)
  * Same problem at the No.2 operator: Beeline specialists say developers often
    do not include telecom infrastructure in new-build projects, and KSK/OSI
    changes block access for days (Digital Business, 3 Feb 2025)
  * Competition agency (AZRK) found barriers to operators' access to
    apartment buildings and to cable-duct technical conditions (Tengrinews; Azattyq Ruhy)
  * When fibre is laid during construction, residents only need to file a
    request after move-in (Zakon.kz, 24 Oct 2023)

The stage-length distributions, cancellation rule, tariff/fee grid are
ASSUMPTIONS (stated below). Seed fixed -> same file every run.
"""
import numpy as np
import pandas as pd

rng = np.random.default_rng(1902)   # 1.9 mln subscribers, 2nd case

CITIES = ["Almaty", "Astana", "Shymkent", "Aktau", "Karaganda"]
CITY_P = [0.32, 0.30, 0.18, 0.10, 0.10]

# ------------------------------------------------------------ buildings
b = []
for i in range(1, 701):
    btype = rng.choice(["new_build", "old_multistorey", "private_house"], p=[0.30, 0.50, 0.20])
    infra = excl = None
    if btype == "new_build":
        year = int(rng.choice([2023, 2024, 2025], p=[0.25, 0.45, 0.30]))
        infra = rng.random() < 0.55                     # fibre laid during construction?
        excl = (not infra) and rng.random() < 0.30      # developer let in another operator only
        party = "developer" if year == 2025 else rng.choice(["developer", "OSI/KSK"], p=[0.4, 0.6])
        comp = True if excl else rng.random() < (0.35 if infra else 0.45)
    elif btype == "old_multistorey":
        year = int(rng.integers(1965, 2016)); infra = True; excl = False
        party = "OSI/KSK"; comp = rng.random() < 0.6
    else:
        year = int(rng.integers(1970, 2023)); infra = False; excl = False
        party = "owner"; comp = rng.random() < 0.2
    b.append(dict(building_code=f"B-{i:04d}", city=rng.choice(CITIES, p=CITY_P), building_type=btype,
                  commission_year=year, infra_preinstalled=infra, exclusive_other_operator=excl,
                  access_party=party, competitor_available=comp))
B = pd.DataFrame(b)
# move-in wave: new builds get ~3x more requests per building
w = B["building_type"].map({"new_build": 3.0, "old_multistorey": 1.0, "private_house": 0.5})
w = w / w.sum()

# ------------------------------------------------------------ requests
N = 3400
start, end_obs = pd.Timestamp("2025-01-06"), pd.Timestamp("2025-12-31")
req_days = rng.integers(0, (pd.Timestamp("2025-09-30") - start).days + 1, N)
fee_grid = {100: 6990, 200: 8490, 500: 10990, 1000: 14990}     # assumption (KZT / month)
rows = []
for k in range(N):
    bl = B.iloc[rng.choice(len(B), p=w.values)]
    t = bl.building_type
    feas = 1 + rng.poisson(1.0)
    if t == "old_multistorey":
        acc, cab = rng.geometric(0.6) - 1, rng.integers(0, 3)
    elif t == "private_house":
        acc, cab = 0, rng.integers(2, 9)
    elif bl.infra_preinstalled:
        acc, cab = rng.geometric(0.7) - 1, rng.integers(0, 2)
    else:
        acc = round(rng.lognormal(np.log(12), 0.55))
        if bl.exclusive_other_operator:
            acc += round(rng.lognormal(np.log(20), 0.5))
        cab = round(rng.gamma(3, 2.5))
    inst = round(rng.gamma(2.2, 1.0) + 0.5)          # technician queue: same for every building type
    total = feas + acc + cab + inst
    p_cxl = min(0.55, 0.02 + 0.007 * max(0, total - 7) + (0.06 if bl.competitor_available and total > 14 else 0))
    rdate = start + pd.Timedelta(days=int(req_days[k]))
    if rng.random() < p_cxl:
        status = "cancelled"
        close = rdate + pd.Timedelta(days=max(1, int(total * rng.uniform(0.35, 0.9))))
    else:
        status = "connected"
        close = rdate + pd.Timedelta(days=int(total))
    if close > end_obs:
        status, close = "pending", pd.NaT
    tariff = int(rng.choice([100, 200, 500, 1000], p=[0.22, 0.36, 0.32, 0.10]))
    rows.append(dict(request_id=f"R25-{k + 1:05d}", request_date=rdate, city=bl.city,
                     building_code=bl.building_code, building_type=t, commission_year=bl.commission_year,
                     infra_preinstalled=bl.infra_preinstalled, exclusive_other_operator=bl.exclusive_other_operator,
                     access_party=bl.access_party, competitor_available=bl.competitor_available,
                     channel=rng.choice(["online", "office", "call_center"], p=[0.55, 0.2, 0.25]),
                     tariff_mbps=tariff, monthly_fee_kzt=fee_grid[tariff] - int(rng.choice([0, 0, 0, 1000])),
                     days_feasibility=feas, days_access=acc, days_cabling=cab, days_install=inst,
                     status=status, close_date=close))
df = pd.DataFrame(rows)
# stages after a cancellation never happened -> leave them empty; pending -> unknown
for col in ["days_feasibility", "days_access", "days_cabling", "days_install"]:
    df[col] = df[col].astype("object")
df.loc[df.status != "connected", ["days_cabling", "days_install"]] = np.nan
df.loc[df.status != "connected", "days_access"] = np.nan

# ------------------------------------------------------------ dirt
r = lambda f: rng.random(len(df)) < f
city_v = {"Almaty": ["Almaty", "Алматы", "ALMATY", "г. Алматы"], "Astana": ["Astana", "Астана", "Нур-Султан", "astana"],
          "Shymkent": ["Shymkent", "Шымкент", "Чимкент"], "Aktau": ["Aktau", "Актау", "Ақтау"],
          "Karaganda": ["Karaganda", "Караганда", "Қарағанды"]}
df["city"] = [rng.choice(city_v[c]) for c in df.city]
bt_v = {"new_build": ["new_build", "новостройка", "ЖК (new)", "new"], "old_multistorey": ["old_multistorey", "старый фонд", "МКД", "old"],
        "private_house": ["private_house", "частный дом", "private", "ИЖС"]}
df["building_type"] = [rng.choice(bt_v[x]) for x in df.building_type]
yn = lambda v: rng.choice(["Y", "да", "есть", "1"]) if v else rng.choice(["N", "нет", "0", "no"])
for col in ["infra_preinstalled", "exclusive_other_operator", "competitor_available"]:
    df[col] = [yn(v) for v in df[col]]
df.loc[r(0.035), "infra_preinstalled"] = ""                   # missing: recoverable from building_code
f = rng.choice(["iso", "dot", "mon"], len(df), p=[0.55, 0.35, 0.10])
rd = df["request_date"]
df["request_date"] = np.where(f == "iso", rd.dt.strftime("%Y-%m-%d"),
                      np.where(f == "dot", rd.dt.strftime("%d.%m.%Y"), rd.dt.strftime("%d-%b-%Y")))
df["close_date"] = df["close_date"].dt.strftime("%Y-%m-%d").fillna("")
for col in ["days_access", "days_cabling", "days_install"]:
    s = df[col].astype(object)
    ok = df[col].notna()
    m = r(0.05) & ok;   s[m] = s[m].astype(int).astype(str) + " дн."
    s[r(0.012) & ok] = 999          # missing-value code used by the call centre
    s[r(0.006) & ok] = -3           # impossible negative duration
    df[col] = s
st_v = {"connected": ["connected", "подключен", "CONNECTED", "Подключено"], "cancelled": ["cancelled", "отказ", "отмена", "CANCELLED"],
        "pending": ["pending", "в работе", "PENDING"]}
df["status"] = [rng.choice(st_v[x]) for x in df.status]
df["tariff_mbps"] = df["tariff_mbps"].astype(object); df["monthly_fee_kzt"] = df["monthly_fee_kzt"].astype(object)
m = r(0.25); df.loc[m, "tariff_mbps"] = df.loc[m, "tariff_mbps"].astype(str) + " Мбит/с"
m = r(0.3);  df.loc[m, "monthly_fee_kzt"] = df.loc[m, "monthly_fee_kzt"].map(lambda v: f"{v:,}".replace(",", " ") + " ₸")
dups = df.sample(48, random_state=7)
df = pd.concat([df, dups]).sample(frac=1, random_state=7).reset_index(drop=True)
df.to_csv("data_raw.csv", index=False)
print(df.shape)
