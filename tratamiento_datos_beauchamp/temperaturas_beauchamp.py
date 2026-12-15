from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.dates as mdates


# ============================================================
# CONFIGURACIÓN
# ============================================================

CARPETA = Path(__file__).resolve().parent

ARCHIVO = CARPETA / "beauchamp_bruto.csv"

DATOS_PROCESADOS = CARPETA / "datos_procesados"
RESULTADOS = CARPETA / "resultados"

MESES = [
    "enero", "febrero", "marzo", "abril",
    "mayo", "junio", "julio", "agosto",
    "septiembre", "octubre", "noviembre", "diciembre"
]


# ============================================================
# LECTURA DE DATOS
# ============================================================

def leer_datos():

    print("\nLeyendo datos históricos de Beauchamp...")

    df = pd.read_csv(ARCHIVO, encoding="utf-8-sig")

    print(f"Registros encontrados: {len(df)}")

    return df


# ============================================================
# CONSTRUCCIÓN DE FECHAS
# ============================================================

def construir_fechas(df):

    print("\nConstruyendo fechas de observación...")

    diccionario_meses = {
        mes: numero
        for numero, mes in enumerate(MESES, start=1)
    }

    mes = (
        df["Mes"]
        .str.strip()
        .str.lower()
        .map(diccionario_meses)
    )

    df["Fecha"] = pd.to_datetime(
        dict(
            year=df["Año"],
            month=mes,
            day=df["Día"]
        )
    )

    if df["Fecha"].isna().any():
        raise ValueError("Hay fechas incorrectas en el CSV.")

    print(f"Fecha inicial: {df['Fecha'].min().date()}")
    print(f"Fecha final:   {df['Fecha'].max().date()}")

    return df


# ============================================================
# CONVERSIÓN DE TEMPERATURAS
# ============================================================

def convertir_temperaturas(df):

    print("\nConvirtiendo temperaturas de Réaumur a Celsius...")

    df["Temperatura (°C)"] = (
        df["Temperatura (grados)"] * 1.25
    )

    print(
        f"Temperaturas disponibles: "
        f"{df['Temperatura (°C)'].count()}"
    )

    print(
        f"Temperaturas ausentes: "
        f"{df['Temperatura (°C)'].isna().sum()}"
    )

    return df

# ============================================================
# TRATAMIENTO DE LA PRESIÓN ATMOSFÉRICA
# Metodología de Brugnara et al. (2015)
# ============================================================

def calcular_presion(df):

    print("\nCalculando presiones atmosféricas...")

    df = df.copy()

    # --------------------------------------------------------
    # CONSTANTES FÍSICAS
    # --------------------------------------------------------

    PULGADA_FRANCESA = 27.07
    GAMMA = 1.82e-4
    DENSIDAD_MERCURIO = 13595.1
    R = 287.05
    GRADIENTE = 0.0065

    # --------------------------------------------------------
    # COORDENADAS Y ALTITUDES ESTIMADAS
    # --------------------------------------------------------

    latitudes = {
        "Bagdad": 33.3152,
        "Basora": 30.5085
    }

    altitudes = {
        "Bagdad": 35,
        "Basora": 5
    }

    ciudad = df["Localidad"].str.strip()

    df["Latitud"] = ciudad.map(latitudes)
    df["Altitud estimada (m)"] = ciudad.map(altitudes)

    if df["Altitud estimada (m)"].isna().any():
        raise ValueError("Hay localidades sin coordenadas.")

    latitud = df["Latitud"]
    h = df["Altitud estimada (m)"]

    T = df["Temperatura (°C)"]

    # --------------------------------------------------------
    # 1. CONVERSIÓN DE PULGADAS Y LÍNEAS A MILÍMETROS
    # --------------------------------------------------------

    df["Barómetro (pulgadas decimales)"] = (
        df["Barómetro (pulgadas)"]
        + df["Barómetro (líneas)"] / 12
    )

    df["Barómetro (mm)"] = (
        df["Barómetro (pulgadas decimales)"]
        * PULGADA_FRANCESA
    )

    # --------------------------------------------------------
    # 2. CORRECCIÓN DE TEMPERATURA A 0 °C
    # Brugnara et al. (2015), ecuación 4
    # --------------------------------------------------------

    df["Barómetro a 0 °C (mm)"] = (
        (1 - GAMMA * T)
        * df["Barómetro (mm)"]
    )

    # --------------------------------------------------------
    # 3. CÁLCULO DE LA GRAVEDAD LOCAL
    # Brugnara et al. (2015), ecuación 7
    # --------------------------------------------------------

    coseno = np.cos(np.radians(2 * latitud))

    df["Gravedad local (m/s²)"] = (
        9.80620 * (
            1
            - 0.0026442 * coseno
            - 0.0000058 * coseno**2
        )
        - 0.000003086 * h
    )

    g = df["Gravedad local (m/s²)"]

    # --------------------------------------------------------
    # 4. CONVERSIÓN A HECTOPASCALES
    # Brugnara et al. (2015), ecuación 5
    # --------------------------------------------------------

    df["Presión de estación (hPa)"] = (
        DENSIDAD_MERCURIO
        * g
        * df["Barómetro a 0 °C (mm)"]
        * 1e-5
    )

    # --------------------------------------------------------
    # 5. REDUCCIÓN AL NIVEL MEDIO DEL MAR
    # Brugnara et al. (2015), ecuación 8
    # --------------------------------------------------------

    T_kelvin = T + 273.15

    df["Presión al nivel del mar (hPa)"] = (
        df["Presión de estación (hPa)"]
        * np.exp(
            (g * h)
            / (R * (T_kelvin + GRADIENTE * h / 2))
        )
    )

    # --------------------------------------------------------
    # 6. MAGNITUD DE LA CORRECCIÓN POR ALTITUD
    # --------------------------------------------------------

    df["Corrección por altitud (hPa)"] = (
        df["Presión al nivel del mar (hPa)"]
        - df["Presión de estación (hPa)"]
    )

    # --------------------------------------------------------
    # 7. CONTROL INICIAL DE CALIDAD
    # --------------------------------------------------------

    df["Control presión"] = np.select(
        [
            df["Barómetro (mm)"].isna(),
            T.isna(),
            df["Barómetro (pulgadas)"].eq(29)
        ],
        [
            "Sin barómetro",
            "Sin temperatura",
            "Revisar 29 pulgadas"
        ],
        default="Calculada"
    )

    print("\nDisponibilidad de presiones:")

    print(df["Control presión"].value_counts())

    return df


# ============================================================
# RESUMEN ESTADÍSTICO
# ============================================================

def resumen_temperaturas(df):

    print("\nRESUMEN ESTADÍSTICO DE TEMPERATURAS (°C)")
    print("-" * 60)

    resumen = (
        df.groupby("Localidad")["Temperatura (°C)"]
        .agg(["count", "min", "max", "mean", "std"])
        .round(2)
    )

    resumen.columns = [
        "N",
        "Mínima",
        "Máxima",
        "Media",
        "Desv. típica"
    ]

    print(resumen)


# ============================================================
# EXPORTACIÓN DE DATOS
# ============================================================

def guardar_datos(df):

    DATOS_PROCESADOS.mkdir(exist_ok=True)

    archivo_salida = (
    DATOS_PROCESADOS / "beauchamp_procesado.csv"
)

    df.to_csv(
        archivo_salida,
        sep=";",
        decimal=",",
        encoding="utf-8-sig",
        index=False
    )

    print(f"\nDatos guardados en:\n{archivo_salida}")
    # ============================================================
# RESUMEN ESTADÍSTICO DE PRESIONES
# ============================================================

def resumen_presiones(df):

    print("\nPRESIÓN AL NIVEL DEL MAR (hPa)")
    print("-" * 65)

    resumen = (
        df.groupby("Localidad")["Presión al nivel del mar (hPa)"]
        .agg(["count", "min", "max", "mean", "std"])
        .round(2)
    )

    resumen.columns = [
        "N",
        "Mínima",
        "Máxima",
        "Media",
        "Desv. típica"
    ]

    print(resumen)

    print("\nCORRECCIÓN MEDIA POR ALTITUD (hPa)")

    print(
        df.groupby("Localidad")["Corrección por altitud (hPa)"]
        .mean()
        .round(3)
    )


# ============================================================
# REPRESENTACIÓN GRÁFICA
# ============================================================

def representar_temperaturas(df):

    print("\nGenerando gráfica de temperaturas...")

    RESULTADOS.mkdir(exist_ok=True)

    fig, ax = plt.subplots(
        figsize=(14, 6),
        layout="constrained"
    )

    colores = {
        "Bagdad": "#12629c",
        "Basora": "#cf5014"
    }

    for ciudad, color in colores.items():

        serie = df[
            df["Localidad"] == ciudad
        ].dropna(subset=["Temperatura (°C)"])

        ax.scatter(
            serie["Fecha"],
            serie["Temperatura (°C)"],
            s=15,
            color=color,
            alpha=0.75,
            linewidths=0,
            label=f"{ciudad} ({len(serie)})"
        )

    # Formato del eje temporal
    def etiqueta(x, posicion):

        fecha = mdates.num2date(x)

        return f"{MESES[fecha.month - 1][:3]}\n{fecha.year}"

    ax.xaxis.set_major_locator(
        mdates.MonthLocator()
    )

    ax.xaxis.set_major_formatter(etiqueta)

    # Título y etiquetas
    ax.set_title(
        "Evolución temporal de la temperatura registrada (1782–1784)",
        fontsize=17,
        pad=16,
        weight="bold"
    )

    ax.set_xlabel("Fecha de observación", fontsize=12)
    ax.set_ylabel("Temperatura (°C)", fontsize=12)

    # Cuadrícula y estética
    ax.set_axisbelow(True)
    ax.grid(color="#e0e6ea")

    ax.spines[["top", "right"]].set_visible(False)

    ax.legend(
        frameon=False,
        loc="upper left",
        ncol=2
    )

    # Guardar gráfica
    archivo_grafica = RESULTADOS / "temperaturas_beauchamp.png"

    fig.savefig(
        archivo_grafica,
        dpi=300,
        bbox_inches="tight"
    )

    print(f"\nGráfica guardada en:\n{archivo_grafica}")

    plt.show()

# ============================================================
# REPRESENTACIÓN GRÁFICA DE PRESIONES
# ============================================================

def representar_presiones(df):

    print("\nGenerando gráfica de presiones...")

    RESULTADOS.mkdir(exist_ok=True)

    fig, ax = plt.subplots(
        figsize=(14, 6),
        layout="constrained"
    )

    colores = {
        "Bagdad": "#12629c",
        "Basora": "#cf5014"
    }

    presion = "Presión al nivel del mar (hPa)"

    # Representación de las observaciones

    for ciudad, color in colores.items():

        serie = df[
            df["Localidad"] == ciudad
        ].dropna(subset=[presion])

        ax.scatter(
            serie["Fecha"],
            serie[presion],
            s=15,
            color=color,
            alpha=0.75,
            linewidths=0,
            label=f"{ciudad} ({len(serie)})"
        )

    # Identificación de las dos anomalías pendientes de revisión

    revisar = df[
        (df["Localidad"] == "Bagdad") &
        (
            (
                (df["Fecha"] == "1783-07-07") &
                (df["Barómetro (pulgadas)"] == 29)
            )
            |
            (
                (df["Fecha"] == "1783-10-26") &
                (df["Barómetro (pulgadas)"] == 27)
            )
        )
    ].dropna(subset=[presion])

    ax.scatter(
        revisar["Fecha"],
        revisar[presion],
        s=90,
        facecolors="none",
        edgecolors="#a32046",
        label="Pendiente de revisión"
    )

    for fecha, valor in zip(
        revisar["Fecha"], revisar[presion]
    ):

        texto = (
            f"{fecha.day} {MESES[fecha.month-1][:3]} "
            f"{fecha.year} · {valor:.2f} hPa"
        )

        ax.annotate(
            texto.replace(".", ","),
            (fecha, valor),
            xytext=(10, 0),
            textcoords="offset points",
            va="center",
            color="#a32046"
        )

    # Formato del eje temporal

    def etiqueta(x, posicion):

        fecha = mdates.num2date(x)

        return f"{MESES[fecha.month - 1][:3]}\n{fecha.year}"

    ax.xaxis.set_major_locator(
        mdates.MonthLocator()
    )

    ax.xaxis.set_major_formatter(etiqueta)

    # Título y etiquetas

    ax.set_title(
        "Evolución temporal de la presión atmosférica "
        "reducida al nivel del mar (1782–1784)",
        fontsize=17,
        pad=16,
        weight="bold"
    )

    ax.set_xlabel(
        "Fecha de observación",
        fontsize=12
    )

    ax.set_ylabel(
        "Presión atmosférica (hPa)",
        fontsize=12
    )

    # Cuadrícula y estética

    ax.set_axisbelow(True)
    ax.grid(color="#e0e6ea")

    ax.spines[["top", "right"]].set_visible(False)

    ax.legend(
        frameon=False,
        loc="upper left"
    )

    # Guardar gráfica

    archivo_grafica = RESULTADOS / "presiones_beauchamp.png"

    fig.savefig(
        archivo_grafica,
        dpi=300,
        bbox_inches="tight"
    )

    print(f"\nGráfica guardada en:\n{archivo_grafica}")


# ============================================================
# PROGRAMA PRINCIPAL
# ============================================================

def main():

    print("=" * 65)
    print("TRATAMIENTO DE DATOS HISTÓRICOS DE BEAUCHAMP")
    print("=" * 65)

    df = leer_datos()

    df = construir_fechas(df)

    df = convertir_temperaturas(df)

    df = calcular_presion(df)

    resumen_temperaturas(df)

    resumen_presiones(df)

    guardar_datos(df)

    representar_temperaturas(df)

    representar_presiones(df)

    print("\nProceso finalizado correctamente.")


if __name__ == "__main__":
    main()