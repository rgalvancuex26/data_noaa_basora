PERIODO = {"Bagdad": "1955–2025", "Basora": "1949–2025"}
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

from estilo_graficas import aplicar_estilo
from grafica_temperaturas_noaa import calcular


# ============================================================
# CONFIGURACIÓN GENERAL
# ============================================================

BASE = Path(__file__).resolve().parent

RESULTADOS = BASE / "resultados"

ARCHIVO_HISTORICO = (
    BASE
    / "tratamiento_datos_beauchamp"
    / "datos_procesados"
    / "beauchamp_procesado.csv"
)

CIUDADES = ["Bagdad", "Basora"]

MESES = [
    "Ene", "Feb", "Mar", "Abr",
    "May", "Jun", "Jul", "Ago",
    "Sep", "Oct", "Nov", "Dic"
]

TMED = "Temperatura media (°C)"
TMAX = "Temperatura máxima (°C)"
TMIN = "Temperatura mínima (°C)"

T_HIST = "Temperatura (°C)"

COLORES = {
    1782: "#973bb5",
    1783: "#0071b2",
    1784: "#cb4b00"
}


# ============================================================
# LECTURA DE DATOS HISTÓRICOS
# ============================================================

def leer_beauchamp():

    print("\nLeyendo observaciones de Beauchamp...")

    df = pd.read_csv(
        ARCHIVO_HISTORICO,
        sep=";",
        decimal=",",
        encoding="utf-8-sig",
        parse_dates=["Fecha"]
    )

    # Seleccionar observaciones con temperatura disponible

    df = df.dropna(
        subset=[T_HIST]
    ).copy()

    # Año auxiliar para superponer todos los años
    # sobre un mismo calendario

    df["Fecha gráfica"] = df["Fecha"].map(
        lambda fecha: fecha.replace(year=2000)
    )

    print(f"Observaciones disponibles: {len(df)}")

    return df
# ============================================================
# LECTURA Y CÁLCULO DE MEDIAS DIARIAS DE BEAUCHAMP
# ============================================================

def leer_beauchamp_medias_diarias():

    print("\nLeyendo observaciones de Beauchamp...")

    df = pd.read_csv(
        ARCHIVO_HISTORICO,
        sep=";",
        decimal=",",
        encoding="utf-8-sig",
        parse_dates=["Fecha"]
    )

    # Eliminar observaciones sin temperatura

    df = df.dropna(subset=[T_HIST]).copy()

    print(f"Observaciones originales: {len(df)}")

    # Agrupar por localidad y fecha completa

    diarias = (
        df.groupby(["Localidad", "Fecha"])[T_HIST]
        .agg(["mean", "count"])
        .reset_index()
    )

    # Renombrar columnas

    diarias = diarias.rename(
        columns={
            "mean": T_HIST,
            "count": "Número de observaciones"
        }
    )

    # Recuperar el año de observación

    diarias["Año"] = diarias["Fecha"].dt.year

    # Resumen de disponibilidad

    print("\nNúmero de días por localidad:")

    print(
        diarias.groupby("Localidad").size()
    )

    print("\nDistribución de observaciones diarias:")

    print(
        pd.crosstab(
            diarias["Localidad"],
            diarias["Número de observaciones"]
        )
    )

    # Guardar las medias diarias en CSV

    RESULTADOS.mkdir(exist_ok=True)

    archivo = RESULTADOS / "medias_diarias_beauchamp.csv"

    diarias.to_csv(
        archivo,
        sep=";",
        decimal=",",
        encoding="utf-8-sig",
        index=False
    )

    # Construir el calendario común para la gráfica

    diarias["Fecha gráfica"] = diarias["Fecha"].map(
        lambda fecha: fecha.replace(year=2000)
    )

    return diarias


# ============================================================
# REPRESENTACIÓN DE LA CLIMATOLOGÍA ACTUAL
# ============================================================

def representar_noaa(ax, climatologia):

    # Construcción del eje temporal común

    fechas = [
        pd.Timestamp(2000, mes, dia)
        for mes, dia in climatologia.index
    ]

    media = climatologia[TMED].to_numpy()
    maxima = climatologia[TMAX].to_numpy()
    minima = climatologia[TMIN].to_numpy()

    # Temperatura media

    ax.plot(
        fechas,
        media,
        color="black",
        linewidth=1.6,
        label="Media NOAA",
        zorder=3
    )

    # Amplitud térmica

    ax.fill_between(
        fechas,
        minima,
        maxima,
        color="#e5eaee",
        label="Mínima–máxima medias NOAA",
        zorder=0
    )

    # Temperatura máxima media

    ax.plot(
        fechas,
        maxima,
        color="#626a70",
        linewidth=0.75,
        zorder=1
    )

    # Temperatura mínima media

    ax.plot(
        fechas,
        minima,
        color="#626a70",
        linewidth=0.75,
        zorder=1
    )


# ============================================================
# REPRESENTACIÓN DE LAS OBSERVACIONES HISTÓRICAS
# ============================================================

def representar_beauchamp(ax, df, ciudad):

    datos = df[
        df["Localidad"] == ciudad
    ]

    # Diferenciar las observaciones por año

    for año, grupo in datos.groupby("Año"):

        ax.scatter(
            grupo["Fecha gráfica"],
            grupo[T_HIST],
            s=12,
            color=COLORES[año],
            alpha=0.82,
            linewidths=0,
            label=f"Beauchamp {año}",
            zorder=4
        )


# ============================================================
# CONFIGURACIÓN DE LOS EJES
# ============================================================

def configurar_ejes(ax, ciudad, letra):

    # Identificación de cada panel

    ax.set_title(
        f"({letra})  {ciudad}",
        loc="left",
        weight="bold"
    )

    ax.set_title(
        f"NOAA {PERIODO[ciudad]}",
        loc="right"
    )

    # Eje vertical

    ax.set_ylabel("Temperatura (°C)")

    ax.set_ylim(-10, 55)

    ax.set_yticks(
        range(-10, 56, 5)
    )

    # Eje horizontal

    posiciones_meses = (
        pd.date_range(
            "2000-01-01",
            periods=12,
            freq="MS"
        )
        + pd.Timedelta(days=14)
    )

    ax.set_xticks(
        posiciones_meses,
        MESES
    )

    ax.set_xlim(
        pd.Timestamp("2000-01-01"),
        pd.Timestamp("2000-12-31")
    )

    # Leyenda

    ax.legend(
        loc="upper left",
        frameon=False,
        labelspacing=0.35
    )


# ============================================================
# REPRESENTACIÓN GRÁFICA COMPARATIVA
# ============================================================

def representar_comparacion(historicos):

    print("\nGenerando gráfica comparativa...")

    RESULTADOS.mkdir(exist_ok=True)

    fig, ejes = plt.subplots(
        2, 1,
        figsize=(11, 8),
        layout="constrained"
    )

    letras = ["a", "b"]

    for ax, ciudad, letra in zip(
        ejes, CIUDADES, letras
    ):

        # Climatología moderna

        climatologia = calcular(ciudad)

        representar_noaa(
            ax,
            climatologia
        )

        # Observaciones históricas

        representar_beauchamp(
            ax,
            historicos,
            ciudad
        )

        # Configuración estética

        configurar_ejes(
            ax,
            ciudad,
            letra
        )

    # Exportar figura

    archivo = (
        RESULTADOS
        / "comparacion_temperaturas.png"
    )

    fig.savefig(
        archivo,
        dpi=300,
        bbox_inches="tight"
    )

    print(f"\nGráfica guardada en:\n{archivo}")

    plt.show()


# ============================================================
# RESUMEN DE OBSERVACIONES HISTÓRICAS
# ============================================================

def mostrar_resumen(df):

    print("\n" + "=" * 65)
    print("RESUMEN DE OBSERVACIONES HISTÓRICAS")
    print("=" * 65)

    resumen = (
        df.groupby(["Localidad", "Año"])[T_HIST]
        .agg(["count", "min", "max", "mean"])
        .round(2)
    )

    resumen.columns = [
        "Observaciones",
        "Mínima",
        "Máxima",
        "Media"
    ]

    print(resumen.to_string())


# ============================================================
# PROGRAMA PRINCIPAL
# ============================================================

def main():

    aplicar_estilo()

    print("=" * 65)
    print("COMPARACIÓN DE TEMPERATURAS BEAUCHAMP - NOAA")
    print("=" * 65)

    historicos = leer_beauchamp()

    mostrar_resumen(historicos)

    representar_comparacion(historicos)

    print("\nProceso finalizado correctamente.")


# ============================================================
# EJECUCIÓN
# ============================================================

if __name__ == "__main__":
    main()