from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import pearsonr

from estilo_graficas import aplicar_estilo


# ============================================================
# CONFIGURACIÓN GENERAL
# ============================================================

BASE = Path(__file__).resolve().parent

RESULTADOS = BASE / "resultados"

DATOS_NOAA = BASE / "datos_procesados"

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

P_HIST = "Presión al nivel del mar (hPa)"
P_NOAA = "Presión media al nivel del mar (hPa)"

AZUL = "#0072B2"


# ============================================================
# LECTURA DE DATOS HISTÓRICOS
# ============================================================

def leer_beauchamp():

    df = pd.read_csv(
        ARCHIVO_HISTORICO,
        sep=";",
        decimal=",",
        encoding="utf-8-sig",
        parse_dates=["Fecha"]
    )

    df = df.dropna(subset=[P_HIST]).copy()

    # Identificación de anomalías documentadas

    anomalia_1 = (
        (df["Localidad"] == "Bagdad")
        & (df["Fecha"] == "1783-07-07")
        & (df["Barómetro (pulgadas)"] == 29)
    )

    anomalia_2 = (
        (df["Localidad"] == "Bagdad")
        & (df["Fecha"] == "1783-10-26")
        & (df["Barómetro (pulgadas)"] == 27)
    )

    df = df.loc[
        ~(anomalia_1 | anomalia_2)
    ].copy()

    # Calendario común

    df["Fecha gráfica"] = df["Fecha"].map(
        lambda fecha: fecha.replace(year=2000)
    )

    return df


# ============================================================
# CLIMATOLOGÍA DIARIA NOAA
# ============================================================

def calcular_noaa(ciudad):

    archivo = (
        DATOS_NOAA
        / f"{ciudad}_2011_2024_limpio.csv"
    )

    df = pd.read_csv(
        archivo,
        sep=";",
        decimal=",",
        encoding="utf-8-sig",
        parse_dates=["Fecha"]
    )

    df = df.dropna(subset=[P_NOAA]).copy()

    # Eliminar el 29 de febrero

    df = df.loc[
        ~((df["Mes"] == 2) & (df["Día"] == 29))
    ].copy()

    # Media diaria multianual

    climatologia = (
        df.groupby(["Mes", "Día"])[P_NOAA]
        .mean()
        .reset_index()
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
# EMPAREJAMIENTO DE LAS SERIES TEMPORALES
# ============================================================

def emparejar_datos(historicos, noaa):

    # Media de las observaciones históricas de cada día

    diarias = (
        historicos.groupby("Fecha")[P_HIST]
        .mean()
        .reset_index()
    )

    diarias["Mes"] = diarias["Fecha"].dt.month
    diarias["Día"] = diarias["Fecha"].dt.day

    # Emparejar por mes y día

    comparacion = pd.merge(
        diarias,
        noaa[["Mes", "Día", P_NOAA]],
        on=["Mes", "Día"],
        how="inner",
        validate="many_to_one"
    )

    comparacion = comparacion.dropna(
        subset=[P_HIST, P_NOAA]
    ).copy()

    return comparacion


# ============================================================
# AJUSTE POR MÍNIMOS CUADRADOS
# ============================================================

def calcular_ajuste(comparacion):

    x = comparacion[P_NOAA].to_numpy()
    y = comparacion[P_HIST].to_numpy()

    # Desplazamiento vertical óptimo

    desplazamiento = np.mean(x - y)

    # Ajuste lineal y = ax + b

    pendiente, intercepto = np.polyfit(x, y, 1)

    # Valores estimados por la regresión

    y_estimado = pendiente * x + intercepto

    # Coeficiente de correlación de Pearson y p-valor

    r, p_valor = pearsonr(x, y)

    # Coeficiente de determinación

    r2 = r**2

    # Error cuadrático medio de la regresión

    rmse = np.sqrt(
        np.mean((y - y_estimado)**2)
    )

    # Error después del desplazamiento constante

    rmse_desplazamiento = np.sqrt(
        np.mean((y + desplazamiento - x)**2)
    )

    return {
        "N": len(x),
        "Pendiente": pendiente,
        "Intercepto": intercepto,
        "Correlación": r,
        "R2": r2,
        "p-valor": p_valor,
        "RMSE": rmse,
        "RMSE desplazamiento": rmse_desplazamiento,
        "Desplazamiento": desplazamiento
    }


# ============================================================
# REPRESENTACIÓN TEMPORAL CON DOBLE EJE
# ============================================================

def representar_temporal(
    ax1, ciudad, noaa, historicos, ajuste
):

    ax2 = ax1.twinx()

    delta = ajuste["Desplazamiento"]

    # Presión media NOAA

    ax1.plot(
        noaa["Fecha gráfica"],
        noaa[P_NOAA],
        color="black",
        linewidth=1.3,
        label="NOAA (2011–2024)"
    )

    # Observaciones individuales de Beauchamp

    ax2.scatter(
        historicos["Fecha gráfica"],
        historicos[P_HIST],
        color=AZUL,
        s=9,
        alpha=0.72,
        linewidths=0,
        label="Beauchamp (1782–1784)"
    )

    # --------------------------------------------------------
    # AJUSTE DEL EJE DERECHO
    # --------------------------------------------------------

    ax1.set_ylim(985, 1040)

    ax2.set_ylim(
        985 - delta,
        1040 - delta
    )

    ax1.set_yticks(range(985, 1041, 5))
    ax2.set_yticks(range(985, 1040, 5))

    # Etiquetas de los ejes

    ax1.set_ylabel(
        "NOAA 2011–2024 (hPa)"
    )

    ax2.set_ylabel(
        "Beauchamp (hPa)",
        color=AZUL
    )

    ax1.tick_params(
        axis="y",
        right=False
    )

    ax2.tick_params(
        axis="y",
        colors=AZUL,
        left=False
    )

    ax2.spines["right"].set_color(AZUL)

    # Eje temporal

    posiciones = (
        pd.date_range(
            "2000-01-01",
            periods=12,
            freq="MS"
        )
        + pd.Timedelta(days=14)
    )

    ax1.set_xticks(
        posiciones,
        MESES
    )

    ax1.set_xlim(
        pd.Timestamp("2000-01-01"),
        pd.Timestamp("2000-12-31")
    )

    # Título

    ax1.set_title(
        ciudad,
        loc="left",
        weight="bold"
    )

    ax1.set_title(
        f"Desplazamiento visual +{delta:.2f} hPa"
        .replace(".", ","),
        loc="right",
        fontsize=10,
        color=AZUL
    )


# ============================================================
# REPRESENTACIÓN DE LA REGRESIÓN LINEAL
# ============================================================

def representar_regresion(ax, comparacion, ajuste):

    x = comparacion[P_NOAA].to_numpy()
    y = comparacion[P_HIST].to_numpy()

    a = ajuste["Pendiente"]
    b = ajuste["Intercepto"]

    r = ajuste["Correlación"]
    r2 = ajuste["R2"]
    p_valor = ajuste["p-valor"]

    # Diagrama de dispersión

    ax.scatter(
        x,
        y,
        color=AZUL,
        s=11,
        alpha=0.65,
        linewidths=0
    )

    # Recta de mínimos cuadrados

    x_ajuste = np.linspace(
        x.min(),
        x.max(),
        100
    )

    y_ajuste = a * x_ajuste + b

    ax.plot(
        x_ajuste,
        y_ajuste,
        color="black",
        linewidth=1.5,
        label="Mínimos cuadrados"
    )

    # Recta de igualdad perfecta y = x

    ax.plot(
        [985, 1035],
        [985, 1035],
        linestyle="--",
        color="grey",
        linewidth=1,
        label="Igualdad"
    )

    # Límites comunes

    ax.set_xlim(985, 1035)
    ax.set_ylim(985, 1035)

    ax.set_xlabel("NOAA (hPa)")
    ax.set_ylabel("Beauchamp (hPa)")

    # Notación científica del p-valor

    mantisa, exponente = f"{p_valor:.2e}".split("e")

    mantisa = mantisa.replace(".", ",")

    exponente = int(exponente)

    # Estadísticos

    ax.set_title(
        (
            f"{len(x)} días   ·   "
            f"r = {r:.3f}   ·   "
            f"R² = {r2:.3f}\n"
            f"p = {mantisa} × 10$^{{{exponente}}}$"
        ).replace(".", ","),
        fontsize=10
    )

    ax.legend(
        loc="upper left",
        frameon=False
    )


# ============================================================
# RESUMEN ESTADÍSTICO
# ============================================================

def mostrar_resultados(ciudad, ajuste):

    print("\n" + "=" * 65)
    print(f"AJUSTE DE PRESIONES - {ciudad.upper()}")
    print("=" * 65)

    print(
        f"Número de días: "
        f"{ajuste['N']}"
    )

    print(
        f"Pendiente: "
        f"{ajuste['Pendiente']:.5f}"
    )

    print(
        f"Ordenada en el origen: "
        f"{ajuste['Intercepto']:.5f}"
    )

    print(
        f"Correlación de Pearson: "
        f"{ajuste['Correlación']:.4f}"
    )

    print(
        f"Coeficiente de determinación R²: "
        f"{ajuste['R2']:.4f}"
    )

    print(
        f"p-valor: "
        f"{ajuste['p-valor']:.4e}"
    )

    print(
        f"RMSE: "
        f"{ajuste['RMSE']:.3f} hPa"
    )

    print(
        f"Desplazamiento óptimo: "
        f"{ajuste['Desplazamiento']:.3f} hPa"
    )


# ============================================================
# PROGRAMA PRINCIPAL
# ============================================================

def main():

    aplicar_estilo()

    RESULTADOS.mkdir(exist_ok=True)

    print("=" * 65)
    print("AJUSTE DE PRESIONES BEAUCHAMP - NOAA")
    print("=" * 65)

    historicos = leer_beauchamp()

    resultados = {}

    fig, ejes = plt.subplots(
        2, 2,
        figsize=(13, 7.5),
        width_ratios=[2, 1],
        layout="constrained"
    )

    for i, ciudad in enumerate(CIUDADES):

        # Seleccionar localidad

        antiguos = historicos[
            historicos["Localidad"] == ciudad
        ].copy()

        # Climatología moderna

        noaa = calcular_noaa(ciudad)

        # Emparejar observaciones

        comparacion = emparejar_datos(
            antiguos,
            noaa
        )

        # Ajuste estadístico

        ajuste = calcular_ajuste(comparacion)

        resultados[ciudad] = ajuste

        mostrar_resultados(ciudad, ajuste)

        # Gráfica temporal

        representar_temporal(
            ejes[i, 0],
            ciudad,
            noaa,
            antiguos,
            ajuste
        )

        # Gráfica de regresión

        representar_regresion(
            ejes[i, 1],
            comparacion,
            ajuste
        )

    # Guardar resultados estadísticos

    resumen = pd.DataFrame.from_dict(
        resultados,
        orient="index"
    )

    resumen.index.name = "Localidad"

    resumen.to_csv(
        RESULTADOS / "ajuste_presiones.csv",
        sep=";",
        decimal=",",
        encoding="utf-8-sig",
        float_format="%.8g"
    )

    # Guardar figura

    fig.savefig(
        RESULTADOS / "ajuste_presiones.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.show()

    print("\nProceso finalizado correctamente.")


# ============================================================
# EJECUCIÓN
# ============================================================

if __name__ == "__main__":
    main()