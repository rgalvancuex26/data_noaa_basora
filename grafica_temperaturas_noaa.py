PERIODO = {"Bagdad": "1955–2025", "Basora": "1949–2025"}
from pathlib import Path
import matplotlib.pyplot as plt
import pandas as pd
from estilo_graficas import aplicar_estilo

BASE = Path(__file__).resolve().parent
SALIDA = BASE / "resultados"
MESES = "Ene Feb Mar Abr May Jun Jul Ago Sep Oct Nov Dic".split()
T = ["Temperatura " + x + " (°C)" for x in ("media", "máxima", "mínima")]

def calcular(ciudad):
    ruta = BASE / "datos_procesados" / f"{ciudad}_completo_limpio.csv"
    d = pd.read_csv(ruta, sep=";", decimal=",", encoding="utf-8-sig")
    d = d.dropna(subset=T).copy()
    d = d.loc[~((d.Mes == 2) & (d.Día == 29))].copy()
    d["Amplitud térmica (°C)"] = d[T[1]] - d[T[2]]
    grupos = d.groupby(["Mes", "Día"])
    r = grupos[T + ["Amplitud térmica (°C)"]].mean()
    r["Años disponibles"] = grupos["Año"].nunique()
    return r

def main():
    SALIDA.mkdir(exist_ok=True)
    aplicar_estilo()
    fig, ejes = plt.subplots(2, 1, figsize=(12, 9), layout="constrained")
    tablas = {}
    for ax, ciudad, letra in zip(ejes, ["Bagdad", "Basora"], "ab"):
        r = tablas[ciudad] = calcular(ciudad)
        x = pd.to_datetime(["2001-%02d-%02d" % fecha for fecha in r.index])
        media, alta, baja = r[T].to_numpy().T
        ax.plot(x, media, color="black", lw=1.9, label="Media")
        ax.plot(x, alta, color="#555555", lw=.85, label="Máxima media")
        ax.plot(x, baja, color="#555555", lw=.85, label="Mínima media")
        ax.fill_between(x, baja, alta, color="#eaf0f3", label="Amplitud térmica",zorder=0)
        ax.set_title(f"({letra})  {ciudad}", loc="left")
        ax.set_title(f"NOAA   ·   {PERIODO[ciudad]}", loc="right")
        ax.set_ylabel("Temperatura (°C)")
        ax.set_xticks(pd.date_range("2001-01-01",periods=12,freq="MS")+pd.Timedelta(days=14),MESES)
        ax.set(xlim=(x[0],x[-1]),ylim=(0,55),yticks=range(0,56,5))
        ax.tick_params(pad=5)
        ax.legend(loc="upper left",frameon=False)
        print(ciudad, len(r), "días del ciclo anual")
    pd.concat(tablas,names=["Localidad"]).to_csv(SALIDA/"climatologia_diaria_NOAA.csv",sep=";",decimal=",",encoding="utf-8-sig",float_format="%.3f")
    fig.savefig(SALIDA/"temperaturas_NOAA.png",dpi=300)
    plt.show()

if __name__ == "__main__":
    main()
