PERIODO = {"Bagdad": "1955–2025", "Basora": "1949–2025"}
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

from estilo_graficas import aplicar_estilo


# ============================================================
# CONFIGURACIÓN GENERAL
# ============================================================

BASE = Path(__file__).resolve().parent

DATOS_NOAA = BASE / "datos_procesados"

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

P_NOAA = "Presión media al nivel del mar (hPa)"

P_HIST = "Presión al nivel del mar (hPa)"

# Colores

COLOR_NOAA = "black"
COLOR_HIST = "#0072B2"

# Excluir las dos observaciones sospechosas
# únicamente de la representación gráfica

EXCLUIR_ANOMALIAS = True

# Utilizar los mismos límites en ambos ejes

MISMA_ESCALA = True


# ============================================================
# LECTURA DE DATOS NOAA
# ============================================================

def leer_noaa(ciudad):

    archivo = (
        DATOS_NOAA
        / f"{ciudad}_completo_limpio.csv"
    )

    print(f"\nLeyendo presiones NOAA de {ciudad}...")

    df = pd.read_csv(
        archivo,
        sep=";",
        decimal=",",
        encoding="utf-8-sig"
    )

    # Eliminar registros sin presión disponible

    df = df.dropna(subset=[P_NOAA]).copy()

    # Eliminar el 29 de febrero

    df = df.loc[
        ~((df["Mes"] == 2) & (df["Día"] == 29))
    ].copy()

    print(f"Registros disponibles: {len(df)}")

    return df


# ============================================================
# CLIMATOLOGÍA DIARIA DE PRESIÓN NOAA
# ============================================================

def calcular_climatologia_noaa(df):

    # Agrupar por día y mes independientemente del año

    grupos = df.groupby(["Mes", "Día"])

    # Calcular los estadísticos diarios multianuales

    climatologia = (
        grupos[P_NOAA]
        .agg(["mean", "std", "min", "max"])
        .reset_index()
    )

    climatologia = climatologia.rename(
        columns={
            "mean": "Presión media",
            "std": "Desviación típica",
            "min": "Presión mínima",
            "max": "Presión máxima"
        }
    )

    # Número de años disponibles para cada fecha

    climatologia["Años disponibles"] = (
        grupos["Año"]
        .nunique()
        .to_numpy()
    )

    # Construir calendario común

    climatologia["Fecha gráfica"] = pd.to_datetime(
        dict(
            year=2000,
            month=climatologia["Mes"],
            day=climatologia["Día"]
        )
    )

    return climatologia


# ============================================================
# LECTURA DE DATOS HISTÓRICOS DE BEAUCHAMP
# ============================================================

def leer_beauchamp():

    print("\nLeyendo presiones históricas de Beauchamp...")

    df = pd.read_csv(
        ARCHIVO_HISTORICO,
        sep=";",
        decimal=",",
        encoding="utf-8-sig",
        parse_dates=["Fecha"]
    )

    # Seleccionar registros con presión disponible

    df = df.dropna(subset=[P_HIST]).copy()

    print(f"Presiones disponibles: {len(df)}")

    # Construir calendario común

    df["Fecha gráfica"] = df["Fecha"].map(
        lambda fecha: fecha.replace(year=2000)
    )

    # Ordenar cronológicamente

    df = df.sort_values(
        ["Localidad", "Fecha", "Hora"]
    )

    return df


# ============================================================
# IDENTIFICACIÓN DE ANOMALÍAS HISTÓRICAS
# ============================================================

def filtrar_anomalias(df):

    # Bagdad, 7 de julio de 1783

    anomalia_1 = (
        (df["Localidad"] == "Bagdad")
        & (df["Fecha"] == "1783-07-07")
        & (df["Barómetro (pulgadas)"] == 29)
    )

    # Bagdad, 26 de octubre de 1783

    anomalia_2 = (
        (df["Localidad"] == "Bagdad")
        & (df["Fecha"] == "1783-10-26")
        & (df["Barómetro (pulgadas)"] == 27)
    )

    anomalias = anomalia_1 | anomalia_2

    if EXCLUIR_ANOMALIAS:

        print(
            f"\nObservaciones sospechosas excluidas "
            f"de la gráfica: {anomalias.sum()}"
        )

        return df.loc[~anomalias].copy()

    return df.copy()


# ============================================================
# RESUMEN ESTADÍSTICO
# ============================================================

def mostrar_resumen(ciudad, noaa, historicos):

    print("\n" + "=" * 65)
    print(f"PRESIONES ATMOSFÉRICAS - {ciudad.upper()}")
    print("=" * 65)

    print(f"\nNOAA ({PERIODO[ciudad]})")
    print("Ciclo diario multianual")

    print(
        f"Media: "
        f"{noaa['Presión media'].mean():.2f} hPa"
    )

    print(
        f"Mínima: "
        f"{noaa['Presión media'].min():.2f} hPa"
    )

    print(
        f"Máxima: "
        f"{noaa['Presión media'].max():.2f} hPa"
    )

    print("\nBEAUCHAMP (1782-1784)")
    print("Observaciones individuales originales")

    print(
        f"Número de observaciones: "
        f"{len(historicos)}"
    )

    print(
        f"Media: "
        f"{historicos[P_HIST].mean():.2f} hPa"
    )

    print(
        f"Mínima: "
        f"{historicos[P_HIST].min():.2f} hPa"
    )

    print(
        f"Máxima: "
        f"{historicos[P_HIST].max():.2f} hPa"
    )


# ============================================================
# REPRESENTACIÓN DE LA PRESIÓN ACTUAL
# EJE VERTICAL IZQUIERDO
# ============================================================

def representar_noaa(ax, noaa, ciudad):

    linea, = ax.plot(
        noaa["Fecha gráfica"],
        noaa["Presión media"],
        color=COLOR_NOAA,
        linewidth=1.5,
        label=f"NOAA ({PERIODO[ciudad]})",
        zorder=3
    )

    ax.set_ylabel(
        "Presión NOAA (hPa)",
        color=COLOR_NOAA
    )

    ax.tick_params(
        axis="y",
        colors=COLOR_NOAA,
        direction="in",
        left=True,
        right=False
    )

    return linea


# ============================================================
# REPRESENTACIÓN DE LA PRESIÓN HISTÓRICA
# EJE VERTICAL DERECHO
# ============================================================

def representar_beauchamp(ax, historicos):

    puntos = ax.scatter(
        historicos["Fecha gráfica"],
        historicos[P_HIST],
        color=COLOR_HIST,
        s=10,
        alpha=0.75,
        linewidths=0,
        label="Beauchamp (1782–1784)",
        zorder=4
    )

    ax.set_ylabel(
        "Presión Beauchamp (hPa)",
        color=COLOR_HIST
    )

    ax.tick_params(
        axis="y",
        colors=COLOR_HIST,
        direction="in",
        left=False,
        right=True
    )

    ax.spines["right"].set_color(COLOR_HIST)

    return puntos


# ============================================================
# CONFIGURACIÓN DEL EJE TEMPORAL
# ============================================================

def configurar_eje_temporal(ax):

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

    ax.tick_params(
        axis="x",
        direction="in",
        top=True,
        bottom=True
    )


# ============================================================
# CONFIGURACIÓN DE LAS ESCALAS DE PRESIÓN
# ============================================================

def configurar_escalas(ax1, ax2):

    if MISMA_ESCALA:

        if EXCLUIR_ANOMALIAS:

            limites = (985, 1040)
            divisiones = range(985, 1041, 5)

        else:

            limites = (975, 1075)
            divisiones = range(975, 1076, 10)

        ax1.set_ylim(*limites)
        ax2.set_ylim(*limites)

        ax1.set_yticks(divisiones)
        ax2.set_yticks(divisiones)

    else:

        # Escalas verticales independientes

        ax1.margins(y=0.10)
        ax2.margins(y=0.10)


# ============================================================
# REPRESENTACIÓN GRÁFICA COMPARATIVA
# ============================================================

def representar_comparacion(tablas_noaa, historicos):

    print("\nGenerando gráfica comparativa de presiones...")

    RESULTADOS.mkdir(exist_ok=True)

    fig, ejes = plt.subplots(
        2, 1,
        figsize=(11, 8),
        layout="constrained"
    )

    letras = ["a", "b"]

    for ax1, ciudad, letra in zip(
        ejes, CIUDADES, letras
    ):

        # Crear segundo eje vertical

        ax2 = ax1.twinx()

        # Seleccionar los datos de cada localidad

        noaa = tablas_noaa[ciudad]

        antiguos = historicos[
            historicos["Localidad"] == ciudad
        ].copy()

        # Representación de NOAA

        linea = representar_noaa(
            ax1,
            noaa, ciudad
        )

        # Representación de Beauchamp

        puntos = representar_beauchamp(
            ax2,
            antiguos
        )

        # Configuración de los ejes

        configurar_eje_temporal(ax1)

        configurar_escalas(ax1, ax2)

        # Título de cada panel

        ax1.set_title(
            f"({letra})  {ciudad}",
            loc="left",
            weight="bold"
        )

        # Leyenda conjunta

        ax1.legend(
            handles=[linea, puntos],
            loc="upper center",
            ncol=2,
            frameon=False,
            handlelength=2.5
        )

        ax1.grid(False)
        ax2.grid(False)

    # Guardar figura

    archivo = (
        RESULTADOS
        / "comparacion_presiones.png"
    )

    fig.savefig(
        archivo,
        dpi=300,
        bbox_inches="tight"
    )

    print(f"\nGráfica guardada en:\n{archivo}")

    plt.show()


# ============================================================
# EXPORTACIÓN DE LA CLIMATOLOGÍA DE PRESIONES
# ============================================================

def guardar_resultados(tablas_noaa):

    RESULTADOS.mkdir(exist_ok=True)

    resumen = pd.concat(
        tablas_noaa,
        names=["Localidad"]
    )

    resumen = resumen.reset_index(level=0)

    resumen = resumen.drop(
        columns=["Fecha gráfica"]
    )

    archivo = (
        RESULTADOS
        / "climatologia_presiones_NOAA.csv"
    )

    resumen.to_csv(
        archivo,
        sep=";",
        decimal=",",
        encoding="utf-8-sig",
        float_format="%.3f",
        index=False
    )

    print(f"\nClimatología guardada en:\n{archivo}")


# ============================================================
# PROGRAMA PRINCIPAL
# ============================================================

def main():

    aplicar_estilo()

    print("=" * 65)
    print("COMPARACIÓN DE PRESIONES BEAUCHAMP - NOAA")
    print("=" * 65)

    # Lectura de datos históricos

    historicos = leer_beauchamp()

    # Preparación de los datos para la gráfica

    historicos_grafica = filtrar_anomalias(historicos)

    tablas_noaa = {}

    for ciudad in CIUDADES:

        # Lectura de datos actuales

        df_noaa = leer_noaa(ciudad)

        # Cálculo de la climatología diaria

        climatologia = calcular_climatologia_noaa(
            df_noaa
        )

        tablas_noaa[ciudad] = climatologia

        # Selección de observaciones históricas

        antiguos = historicos[
            historicos["Localidad"] == ciudad
        ]

        # Resumen estadístico

        mostrar_resumen(
            ciudad,
            climatologia,
            antiguos
        )

    # Exportar climatología moderna

    guardar_resultados(tablas_noaa)

    # Generar gráfica comparativa

    representar_comparacion(
        tablas_noaa,
        historicos_grafica
    )

    print("\nProceso finalizado correctamente.")


# ============================================================
# EJECUCIÓN
# ============================================================

if __name__ == "__main__":
    main()