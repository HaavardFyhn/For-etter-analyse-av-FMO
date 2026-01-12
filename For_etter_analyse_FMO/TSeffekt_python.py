import numpy as np
import geopandas as gpd
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import json


database = r"Skriv inn hvor du lagrer dataen"
ulykker = gpd.read_file(database, layer="ulykker_alvorlighetsgrad_ved_FMO_2felts_70_80_dekkebredde_u_atk_midtrekkverk_motorveg").to_crs(25833)
veg = gpd.read_file(database, layer="FMO_2felts_70_80_dekkebredde_u_atk_midtrekkverk_motorveg_med_ulykker").to_crs(25833)

fylker = {
  3: "Oslo",
  11: "Rogaland",
  15: "Møre og Romsdal",
  18: "Nordland",
  31: "Østfold",
  32: "Akershus",
  33: "Buskerud",
  34: "Innlandet",
  39: "Vestfold",
  40: "Telemark",
  42: "Agder",
  46: "Vestland",
  50: "Trøndelag",
  55: "Troms",
  56: "Finnmark"
}

class Normale_ulykker:
    def __init__(self, lengde, aar, antall_aar, ulykkestype, adt, adt_aar, fart, kjorefelt, krysstype,vegtype, midtdeler, fmo, atk, belysning, fylke):
        self.ulykkestype = ulykkestype
        self.fart = fart
        self.kjorefelt = kjorefelt
        self.krysstype = krysstype
        self.vegtype = vegtype
        self.midtdeler = midtdeler
        self.fmo = fmo
        self.atk = atk
        self.belysning = belysning
        self.fylke = fylke
        self.lengde = lengde
        self.antall_aar = antall_aar   
        self.aar = aar
        self.adt = adt * self.ADT_vekst(adt_aar)  

        self.antall_predikerte = np.exp(self.adt_koeff() + self.fart_koeff() + self.kjorefelt_koeff() + self.krysstype_koeff() + self.vegtype_koeff() + self.midtdeler_koeff() + self.fmo_koeff() + self.akt_koeff() + self.belysning_koeff() + self.fylke_koeff() + self.konstantterm() + self.lengdeaar_koeff())

        self.antall_normale = self.antall_predikerte * self.finn_trend()

        self.overspredning_psu = np.exp(np.log(self.lengde)*0.653 + np.log(self.antall_aar)*0.086 + np.log(self.adt)*0.375 - 6.650)
        self.overspredning_dr = np.exp(np.log(self.lengde)*1.509 + np.log(self.antall_aar)*1.575 + np.log(self.adt)*0.848 - 21.672) 
        self.overspredning_hs = np.exp(np.log(self.lengde)*1.509 + np.log(self.antall_aar)*1.575 + np.log(self.adt)*0.848 - 11.024) 


    def adt_koeff(self):
        if self.ulykkestype == "psu":
            return np.log(self.adt) * 0.874

        if self.ulykkestype == "dr/hs":
            return np.log(self.adt) * 0.814

    def fart_koeff(self):
        if self.ulykkestype == "psu":
            if self.fart == 30:
                return 0.213
            elif self.fart == 40:
                return 0.181
            elif self.fart == 50:
                return 0.112
            elif self.fart == 60:
                return -0.032
            elif self.fart == 70:
                return -0.101
            elif self.fart == 80:
                return 0.0
            elif self.fart == 90:
                return -0.211
            elif self.fart == 100:
                return -0.685
            elif self.fart == 110:
                return -0.829
            
        if self.ulykkestype == "dr/hs":
            if self.fart == 30:
                return -0.237
            elif self.fart == 40:
                return -0.027
            elif self.fart == 50:
                return -0.134
            elif self.fart == 60:
                return -0.314
            elif self.fart == 70:
                return -0.230
            elif self.fart == 80:
                return 0.0
            elif self.fart == 90:
                return -0.066
            elif self.fart == 100:
                return -0.278
            elif self.fart == 110:
                return -0.278
        
    def kjorefelt_koeff(self):
        if self.ulykkestype == "psu":
            if self.kjorefelt == 2:
                return 0.0
            elif self.kjorefelt == 3:
                return 0.073
            elif self.kjorefelt == 4:
                return 0.298
            elif self.kjorefelt == 5:
                return 0.517
            elif self.kjorefelt > 5:
                return 0.675
    
        if self.ulykkestype == "dr/hs":
            if self.kjorefelt == 2:
                return 0.0
            elif self.kjorefelt == 3:
                return -0.500
            elif self.kjorefelt == 4:
                return 0.231
            elif self.kjorefelt == 5:
                return 0.001
            elif self.kjorefelt > 5:
                return 0.001

    def krysstype_koeff(self):
        if self.ulykkestype == "psu":
            if self.krysstype == "x-kryss":
                return 0.416
            elif self.krysstype == "t-kryss":
                return 0.147
            elif self.krysstype == "rundkjoring":
                return 0.035
            elif self.krysstype == "rampe":
                return 0.300
            else:
                return 0.0
            
        if self.ulykkestype == "dr/hs":
            if self.krysstype == "x-kryss":
                return 0.433
            elif self.krysstype == "t-kryss":
                return 0.073
            elif self.krysstype == "rundkjoring":
                return -0.146
            elif self.krysstype == "rampe":
                return 0.070
            else:
                return 0.0
            
    def vegtype_koeff(self):
        if self.ulykkestype == "psu":
            if self.vegtype == "motorveg":
                return -0.288
            elif self.vegtype == "tofelts planskilt":
                return -0.405
            elif self.vegtype == "øvrig ten-t":
                return -0.035
            elif self.vegtype == "øvrig ev/rv" or self.vegtype == "E" or self.vegtype == "R":
                return -0.012
            elif self.vegtype == "fylkesveg" or self.vegtype == "F":
                return 0.0
            
        if self.ulykkestype == "dr/hs":
            if self.vegtype == "motorveg":
                return -0.373
            elif self.vegtype == "tofelts plansksilt":
                return -0.497
            elif self.vegtype == "øverig ten-t":
                return 0.192
            elif self.vegtype == "øverig ev/rv" or self.vegtype == "E" or self.vegtype == "R":
                return 0.116
            elif self.vegtype == "fylkesveg" or self.vegtype == "F":
                return 0.0
    
    def midtdeler_koeff(self):
        if self.ulykkestype == "psu":
            if self.midtdeler == "ingen":
                return 0.0
            elif self.midtdeler == "kun midtdeler":
                return -0.056
            elif self.midtdeler == "kun midtrekkverk":
                return -0.520
            elif self.midtdeler == "begge":
                return -0.634
            
        if self.ulykkestype == "dr/hs":
            if self.midtdeler == "ingen":
                return 0.0
            elif self.midtdeler == "kun midtdeler":
                return 0.031
            elif self.midtdeler == "kun midtrekkverk":
                return -1.093
            elif self.midtdeler == "begge":
                return -1.077
    
    def fmo_koeff(self):
        if self.ulykkestype == "psu":
            if self.fmo == "ja":
                return -0.427
            else:
                return 0.0
            
        if self.ulykkestype == "dr/hs":
            if self.fmo == "ja":
                return -0.355
            else:
                return 0.0

    def akt_koeff(self):
        if self.ulykkestype == "psu":
            if self.atk == "sakt":
                return -0.427
            elif self.atk == "pakt":
                return 0.111
            else:
                return 0.0
        
        if self.ulykkestype == "dr/hs":
            if self.atk == "sakt":
                return -0.093
            elif self.atk == "pakt":
                return 0.007
            else:
                return 0.0

    def belysning_koeff(self):
        if self.ulykkestype == "psu":
            if self.belysning == "ja":
                return 0.033
            else:
                return 0.0
            
        if self.ulykkestype == "dr/hs":
            if self.belysning == "ja":
                return -0.022
            else:
                return 0.0
    
    def fylke_koeff(self):
        if self.ulykkestype == "psu":
            if self.fylke == "Østfold":
                return 0.337
            elif self.fylke == "Akershus":
                return 0.071
            elif self.fylke == "Oslo":
                return 0.166
            elif self.fylke == "Hedemark":
                return -0.137
            elif self.fylke == "Oppland":
                return 0.155
            elif self.fylke == "Innlandet":
                return (-0.137+0.155)/2
            elif self.fylke == "Buskerud":
                return -0.108
            elif self.fylke == "Vestfold":
                return 0.233
            elif self.fylke == "Telemark":
                return 0.324
            elif self.fylke == "Aust-Agder":
                return 0.161
            elif self.fylke == "Vest-Agder":
                return 0.012
            elif self.fylke == "Agder":
                return (0.161+0.012)/2
            elif self.fylke == "Rogaland":
                return 0.0
            elif self.fylke == "Hordaland":
                return 0.287
            elif self.fylke == "Sogn og Fjorlandet":
                return 0.154
            elif self.fylke == "Vestland":
                return (0.287 + 0.154)/2
            elif self.fylke == "Møre og Romsdal":
                return 0.111
            elif self.fylke == "Trøndelag":
                return -0.107
            elif self.fylke == "Nordland":
                return -0.077
            elif self.fylke == "Troms":
                return -0.319
            elif self.fylke == "Finnmark":
                return -0.175
        
        if self.ulykkestype == "dr/hs":
            if self.fylke == "Østfold":
                return 0.064
            elif self.fylke == "Akershus":
                return 0.198
            elif self.fylke == "Oslo":
                return 0.078
            elif self.fylke == "Hedemark":
                return 0.040
            elif self.fylke == "Oppland":
                return 0.367
            elif self.fylke == "Innlandet":
                return (0.367+0.040)/2
            elif self.fylke == "Buskerud":
                return 0.065
            elif self.fylke == "Vestfold":
                return 0.247
            elif self.fylke == "Telemark":
                return 0.195
            elif self.fylke == "Aust-Agder":
                return -0.252
            elif self.fylke == "Vest-Agder":
                return 0.084
            elif self.fylke == "Agder":
                return (0.195-0.252)/2
            elif self.fylke == "Rogaland":
                return 0.0
            elif self.fylke == "Hordaland":
                return 0.231
            elif self.fylke == "Sogn og Fjorlandet":
                return -0.064
            elif self.fylke == "Vestland":
                return (-0.064 + 0.231)/2
            elif self.fylke == "Møre og Romsdal":
                return 0.036
            elif self.fylke == "Trøndelag":
                return -0.180
            elif self.fylke == "Nordland":
                return -0.030
            elif self.fylke == "Troms":
                return -0.305
            elif self.fylke == "Finnmark":
                return -0.173
        #print(self.fylke)

    def lengdeaar_koeff(self):
        return np.log(self.lengde * self.antall_aar)

    def konstantterm(self):
        if self.ulykkestype == "psu":
            return -16.436

        if self.ulykkestype == "dr/hs":
            return -17.398

    def finn_trend(self):
        trend_array_psu = [2.6056,
                        2.4785,
                        2.3577,
                        2.2427,
                        2.1333,
                        2.0292,
                        1.9303,
                        1.8361,
                        1.7466,
                        1.6614,
                        1.5804,
                        1.5033,
                        1.4300,
                        1.3602,
                        1.2939,
                        1.2308,
                        1.1708,
                        1.1137,
                        1.0000,
                        1.0077,
                        0.9585,
                        0.9118,
                        0.8673,
                        0.8250,
                        0.7848,
                        0.7465,
                        0.7101,
                        0.6755,
                        0.6425,
                        0.6112,
                        0.5814,
                        0.5530,
                        0.5261,
                        0.5004,
                        0.4760,
                        0.4528,
                        0.4307,
                        0.4097,
                        0.3897,
                        0.3707,
                        0.3526]
        
        trend_array_dr_hs = [2.0763,
                            1.9969,
                            1.9205,
                            1.8471,
                            1.7764,
                            1.7085,
                            1.6431,
                            1.5803,
                            1.5198,
                            1.4617,
                            1.4058,
                            1.3520,
                            1.3003,
                            1.2506,
                            1.2027,
                            1.1567,
                            1.1125,
                            1.0699,
                            1.0000,
                            0.9897,
                            0.9518,
                            0.9154,
                            0.8804,
                            0.8467,
                            0.8143,
                            0.7832,
                            0.7532,
                            0.7244,
                            0.6967,
                            0.6701,
                            0.6444,
                            0.6198,
                            0.5961,
                            0.5733,
                            0.5513,
                            0.5303,
                            0.5100,
                            0.4905,
                            0.4717,
                            0.4537,
                            0.4363
                            ]
        if self.ulykkestype == "psu":
            return trend_array_psu[int(self.aar - 2000)]
        if self.ulykkestype == "dr/hs":
            return trend_array_dr_hs[int(self.aar - 2000)]

    def ADT_vekst(self, adt_aar):
        
        kumulativ_fylkesvegar_2010_2024 = [
            100.0,    # 2010
            101.0,    # 2011
            102.2,    # 2012
            103.2,    # 2013
            105.0,    # 2014
            106.5,    # 2015
            107.1,    # 2016
            108.2,    # 2017
            108.1,    # 2018
            107.8,    # 2019
            102.8,    # 2020
            106.0,    # 2021
            107.7,    # 2022
            108.5,    # 2023
            109.2     # 2024
        ]
        kumulativ_europa_riksvegar_2010_2024 = [
            100.0,    # 2010
            101.5,    # 2011
            103.2,    # 2012
            104.6,    # 2013
            106.3,    # 2014
            108.8,    # 2015
            109.4,    # 2016
            110.9,    # 2017
            111.3,    # 2018
            112.0,    # 2019
            103.7,    # 2020
            107.9,    # 2021
            113.6,    # 2022
            114.5,    # 2023
            115.3     # 2024
        ]

        kumulativ_lette_kjoretoy_1998_2024 = [
            100.0,    # 1998
            101.9,    # 1999
            103.6,    # 2000
            106.1,    # 2001
            109.2,    # 2002
            111.1,    # 2003
            113.1,    # 2004
            115.8,    # 2005
            117.4,    # 2006
            120.6,    # 2007
            122.1,    # 2008
            123.3,    # 2009
            124.6,    # 2010
            126.2,    # 2011
            128.3,    # 2012
            129.9,    # 2013
            132.1,    # 2014
            134.5,    # 2015
            134.7,    # 2016
            135.9,    # 2017
            135.9,    # 2018
            136.2,    # 2019
            127.2,    # 2020
            131.9,    # 2021
            137.1,    # 2022
            138.7,    # 2023
            139.7     # 2024
        ]
        min_aar = 2010
        if self.aar < 2010:
            ADT_trend = kumulativ_lette_kjoretoy_1998_2024.copy()
            min_aar == 1998
        elif self.vegtype == "E" or self.vegtype == "R":
            ADT_trend = kumulativ_europa_riksvegar_2010_2024.copy()
        else:
            ADT_trend = kumulativ_fylkesvegar_2010_2024.copy()
        return ADT_trend[int(min(self.aar,2024) - min_aar)] / ADT_trend[int(min(adt_aar,2024) - min_aar)]

def beregn_antall_normale(veg, ulykkestype = "psu", periode = "Etter", vegbredde_min = 7.0, vegbredde_maks = 7.5, tidsperiode = 4, ekskluder_lett_skadde = False):
    mu_total = 0
    var_total = 0
    total_lengde = 0
    antall_forventet = 0
    totalt_antall_normal = 0
    totalt_antall_reg_ulykker = 0 
    #
    for _, row in veg.iterrows():
        if pd.isna(row["ÅDT__total"]) or row["ÅDT__total"] <= 0 or pd.isna(row["Etableringsår"]) or pd.isna(row["Etableringsår"]) or pd.isna(row["Etableringsår"]) or pd.isna(row["Fartsgrense"]) or pd.isna(row["vegkategori"]):
            continue
        if row["Dekkebredde"] > vegbredde_maks or row["Dekkebredde"] < vegbredde_min or row["Etableringsår"] > 2025 - tidsperiode:
            continue
        normale = Normale_ulykker(
            lengde=row.geometry.length,
            aar=row["Etableringsår"] + tidsperiode // 2 * (1 if periode == "Etter" else -1),
            antall_aar=tidsperiode,                 
            ulykkestype=ulykkestype,
            adt=row["ÅDT__total"],
            adt_aar=row["År__gjelder_for"],
            fart=row["Fartsgrense"],
            kjorefelt=2,
            krysstype=None,
            vegtype=row["vegkategori"],
            midtdeler="ingen",
            fmo="nei",
            atk=None,
            belysning=None,
            fylke=fylker[row["fylke"]]
        )
        total_lengde += row.geometry.length
        mu_i = normale.antall_predikerte
        phi_i = normale.overspredning_psu
        var_i = mu_i + mu_i**2 / phi_i

        mu_total += mu_i
        totalt_antall_normal += normale.antall_normale
        var_total += var_i
        eb_vekt = 1/(1+(mu_i/phi_i))

        antall_registrete_ulykker = 0
        ulykker_år_etter_etableringsår = row["ulykker_meta"]

        if row["ulykker_meta"] and row["ulykker_meta"] != "":
            ulykker_år_etter_etableringsår = json.loads(row["ulykker_meta"])

            for ulykke in ulykker_år_etter_etableringsår:

                if ekskluder_lett_skadde and ulykke["alvorlighetsgrad_summert"] == "Ulykke med lettere skadde":
                    continue

                aar = int(ulykke["aar_etter_etablering_FMO"])

                if periode == "Etter":
                    if aar > 0 and aar <= tidsperiode:
                        antall_registrete_ulykker += 1
                else:
                    if aar < 0 and aar >= -tidsperiode:
                        antall_registrete_ulykker += 1

        totalt_antall_reg_ulykker += antall_registrete_ulykker
        antall_forventet += eb_vekt * normale.antall_normale + (1 - eb_vekt) * antall_registrete_ulykker

    phi_effektiv = mu_total**2 / (var_total - mu_total)
    return totalt_antall_normal, phi_effektiv, antall_forventet, total_lengde, totalt_antall_reg_ulykker

def tell_registrerte_ulykker(
    ulykker,
    aar_sign,
    vegbredde_min,
    vegbredde_maks,
    tidsperiode,
    ekskluder_lett_skadde=True
):
    mask = (
        (ulykker["Dekkebredde"] >= vegbredde_min) &
        (ulykker["Dekkebredde"] <= vegbredde_maks) & 
        (ulykker["år_etter_etablering_FMO"] != 0) & 
        (ulykker["år_etter_etablering_FMO"] >= -tidsperiode) & 
        (ulykker["år_etter_etablering_FMO"] <= tidsperiode)
    )

    if aar_sign == "<0":
        mask &= ulykker["år_etter_etablering_FMO"] < 0
    else:
        mask &= ulykker["år_etter_etablering_FMO"] > 0

    if ekskluder_lett_skadde:
        mask &= ulykker["alvorlighetsgrad_summert"] != "Ulykke med lettere skadde"

    return len(ulykker[mask])


def analyser_ulykker(
    veg,
    ulykker,
    ulykkestype,
    vegbredde_min,
    vegbredde_maks,
    tidsperiode,
    label=""
):
    #reg_for = tell_registrerte_ulykker(
    #    ulykker, "<0", vegbredde_min, vegbredde_maks, tidsperiode,
    #    ekskluder_lett_skadde=(ulykkestype == "dr/hs")
    #)
    #reg_etter = tell_registrerte_ulykker(
    #    ulykker, ">0", vegbredde_min, vegbredde_maks, tidsperiode,
    #    ekskluder_lett_skadde=(ulykkestype == "dr/hs")
    #)

    beregnet_for, overspredning_for, antall_forventet_for, total_lengde, reg_for = beregn_antall_normale(
        veg,
        ulykkestype=ulykkestype,
        periode="Før",
        vegbredde_min=vegbredde_min,
        vegbredde_maks=vegbredde_maks,
        tidsperiode=tidsperiode,
        ekskluder_lett_skadde=(ulykkestype == "dr/hs")
    )

    beregnet_etter, overspredning_etter, antall_forventet_etter, total_lengde, reg_etter = beregn_antall_normale(
        veg,
        ulykkestype=ulykkestype,
        periode="Etter",
        vegbredde_min=vegbredde_min,
        vegbredde_maks=vegbredde_maks,
        tidsperiode=tidsperiode,
        ekskluder_lett_skadde=(ulykkestype == "dr/hs")
    )
    eb_vekt_etter = 1/(1+(beregnet_etter/overspredning_etter))



    forventet = eb_vekt_etter * beregnet_etter + (1 - eb_vekt_etter) * reg_etter
    avvik = reg_etter - forventet
    prosent = avvik / forventet if forventet > 0 else float("nan")
    prosent_effekt = ((reg_etter - reg_for) / reg_for)
    
    


    print("\n" + "=" * 40)
    print(f"Ulykkesanalyse: {label}")
    print(f"Ulykkestype: {ulykkestype}")
    #print(f"Vegbredde: {vegbredde_min} – {vegbredde_maks} m")
    print(f"Antall år på før- og etter-perioden: {tidsperiode}")
    print(f"Total lengde veg: {total_lengde/1000:.2f} km")

    print("-" * 40)

    print(f"Registrerte ulykker før:     {reg_for}")
    print(f"Registrerte ulykker etter:   {reg_etter}")
    print(f"Prosentvis effekt av tiltak: {prosent_effekt:.1%}")
    print()
    print(f"Beregnet (normalt) før:      {beregnet_for:.2f}")
    print(f"Beregnet (normalt) etter:    {beregnet_etter:.2f}")
    print(f"Overspredning etter:         {overspredning_for:.2f}")
    print(f"eb_vekt_for etter:           {eb_vekt_etter:.2f}")
    print()
    print(f"Forventet ulykker etter:     {forventet:.2f}")
    print(f"Forventet2 ulykker etter:     {antall_forventet_etter:.2f}")
    print(f"Faktisk etter:               {reg_etter}")
    print(f"Avvik:                       {avvik:+.2f}")
    print(f"Prosentvis avvik:            {prosent:+.1%}")
    print("=" * 40)

def filtrer_pa_dekkebredde(veg, min_bredde, maks_bredde):
    """
    Returnerer veger med dekkebredde innenfor [min_bredde, maks_bredde].
    """
    return veg[
        veg["Dekkebredde"].notna() &
        (veg["Dekkebredde"] >= min_bredde) &
        (veg["Dekkebredde"] <= maks_bredde)
    ].copy()



tidsperiode = 4
veg = veg[veg["Fartsgrense"] == 80].copy()
ulykker = ulykker[ulykker["Fartsgrense"] == 80].copy()
for ulykkestype in ["dr/hs", "psu"]:
    analyser_ulykker(
        veg,
        ulykker,
        ulykkestype,
        vegbredde_min=0.0,
        vegbredde_maks=100.0,
        tidsperiode=tidsperiode,
        label="Alle vegbredder"
    )


for ulykkestype in ["dr/hs", "psu"]:
    analyser_ulykker(
        veg,
        ulykker,
        ulykkestype,
        vegbredde_min=7.0,
        vegbredde_maks=7.5,
        tidsperiode=tidsperiode,
        label="Vegbredde 7.0–7.5 m"
    )
