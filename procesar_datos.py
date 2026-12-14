
from pathlib import Path
import pandas as pd


# ============================================================
# CONFIGURACIÓN
# ============================================================

CARPETA = Path(__file__).resolve().parent
SALIDA = CARPETA / 'datos_procesados'

ANIO_INICIAL = 2011
ANIO_FINAL = 2024


# ============================================================
# VARIABLES METEOROLÓGICAS
# ============================================================

# Columna original: (columna final, código de ausencia,
#                    factor de conversión, desplazamiento)

VARIABLES = {
    'Temperatura media (°F)': (
        'Temperatura media (°C)', 9999.9, 5/9, -32
    ),
    'Temperatura máxima (°F)': (
        'Temperatura máxima (°C)', 9999.9, 5/9, -32
    ),
    'Temperatura mínima (°F)': (
        'Temperatura mínima (°C)', 9999.9, 5/9, -32
    ),
    'Punto de rocío medio (°F)': (
        'Punto de rocío medio (°C)', 9999.9, 5/9, -32
    ),
    'Presión media al nivel del mar (hPa)': (
        'Presión media al nivel del mar (hPa)', 9999.9, 1, 0
    ),
    'Precipitación acumulada (pulgadas)': (
        'Precipitación registrada (mm)', 99.99, 25.4, 0
    ),
    'Velocidad media del viento (nudos)': (
        'Velocidad media del viento (m/s)',
        999.9, 1852/3600, 0
    ),
    'Velocidad máxima sostenida del viento (nudos)': (
        'Velocidad máxima sostenida del viento (m/s)',
        999.9, 1852/3600, 0
    ),
}


ATRIBUTOS = [
    'Número de observaciones de temperatura',
    'Número de observaciones de punto de rocío',
    'Número de observaciones de presión al nivel del mar',
    'Número de observaciones de viento',
    'Indicador de temperatura máxima',
    'Indicador de temperatura mínima',
    'Indicador de precipitación',
    'Archivo de origen',
]


# ============================================================
# EXPORTACIÓN DE CSV COMPATIBLES CON EXCEL
# ============================================================

def guardar_csv(df, archivo, decimales=4):

    df.to_csv(
        archivo,
        sep=';',
        decimal=',',
        encoding='utf-8-sig',
        float_format=f'%.{decimales}f',
        date_format='%Y-%m-%d',
        na_rep='',
        index=False
    )


# ============================================================
# PROCESAMIENTO DE LOS DATOS
# ============================================================

def procesar(archivo):

    # Leer los CSV organizados originales.
    # Estos archivos todavía utilizan el punto decimal.

    df = pd.read_csv(
        archivo,
        sep=';',
        encoding='utf-8-sig',
        dtype=str
    )

    # Convertir las fechas
    df['Fecha'] = pd.to_datetime(
        df['Fecha'],
        format='%Y-%m-%d',
        errors='raise'
    )

    # Seleccionar los años de interés
    df = df[
        df['Fecha'].dt.year.between(
            ANIO_INICIAL, ANIO_FINAL
        )
    ].copy()

    # Comprobar que existen datos
    if df.empty:
        raise ValueError(
            f'Sin datos en el periodo: {archivo.name}'
        )

    # Comprobar fechas duplicadas
    if df['Fecha'].duplicated().any():
        raise ValueError(
            f'Fechas duplicadas en {archivo.name}; '
            'revisar antes de continuar.'
        )

    # Comprobar que existe una única estación
    if df['Identificador de estación'].nunique() != 1:
        raise ValueError(
            f'Se esperaba una sola estación en {archivo.name}'
        )

    ciudad = archivo.name.split('_')[0]

    # Ordenar cronológicamente
    df = df.set_index('Fecha').sort_index()


    # --------------------------------------------------------
    # Crear un calendario completo
    # --------------------------------------------------------

    calendario = pd.date_range(
        f'{ANIO_INICIAL}-01-01',
        f'{ANIO_FINAL}-12-31',
        name='Fecha'
    )

    out = pd.DataFrame(index=calendario)

    out['Año'] = calendario.year
    out['Mes'] = calendario.month
    out['Día'] = calendario.day

    out['Registro NOAA disponible'] = calendario.isin(
        df.index
    )

    out['Identificador de estación'] = (
        df['Identificador de estación'].iloc[0]
    )


    # --------------------------------------------------------
    # Limpieza y conversión de unidades
    # --------------------------------------------------------

    for original, (
        nombre, ausente, factor, desplazamiento
    ) in VARIABLES.items():

        # Convertir a formato numérico
        x = pd.to_numeric(
            df[original],
            errors='raise'
        )

        # Sustituir códigos de ausencia por NaN
        x = x.mask(x.eq(ausente))

        # Convertir las unidades
        out[nombre] = (x + desplazamiento) * factor


    # --------------------------------------------------------
    # Amplitud térmica diaria
    # --------------------------------------------------------

    out['Amplitud térmica (°C)'] = (
        out['Temperatura máxima (°C)']
        - out['Temperatura mínima (°C)']
    )


    # --------------------------------------------------------
    # Conservar los atributos de las observaciones
    # --------------------------------------------------------

    for col in ATRIBUTOS:
        out[col] = df[col]


    # --------------------------------------------------------
    # Tratamiento de las precipitaciones
    # --------------------------------------------------------

    # D, F y G representan acumulaciones nominales de 24 h.

    flag = (
        out['Indicador de precipitación']
        .str.strip()
        .str.upper()
    )

    out['Precipitación con cobertura de 24 h (mm)'] = (
        out['Precipitación registrada (mm)']
        .where(flag.isin(['D', 'F', 'G']))
    )


    # --------------------------------------------------------
    # Comprobar extremos térmicos
    # --------------------------------------------------------

    out['Revisar extremos térmicos'] = (
        out['Temperatura máxima (°C)']
        .lt(out['Temperatura mínima (°C)'])
    )

    out['Amplitud térmica (°C)'] = (
        out['Amplitud térmica (°C)']
        .mask(out['Revisar extremos térmicos'])
    )


    # ========================================================
    # DISPONIBILIDAD DE LAS VARIABLES
    # ========================================================

    variables = [v[0] for v in VARIABLES.values()] + [
        'Amplitud térmica (°C)',
        'Precipitación con cobertura de 24 h (mm)'
    ]

    resumen = []

    for (anio, mes), grupo in out.groupby(['Año', 'Mes']):

        for var in variables:

            n = int(grupo[var].notna().sum())

            resumen.append({
                'Ciudad': ciudad,
                'Año': anio,
                'Mes': mes,
                'Variable': var,
                'Días esperados': len(grupo),
                'Días válidos': n,
                'Días sin dato': len(grupo) - n,
                'Cobertura (%)': round(
                    100 * n / len(grupo), 2
                )
            })


    # ========================================================
    # GUARDAR DATOS PROCESADOS
    # ========================================================

    archivo_salida = (
        SALIDA
        / f'{ciudad}_{ANIO_INICIAL}_{ANIO_FINAL}_limpio.csv'
    )

    # Recuperar Fecha como columna normal para exportarla
    # sin introducir índices adicionales.

    out_exportar = out.reset_index()

    guardar_csv(
        out_exportar,
        archivo_salida,
        decimales=4
    )


    # ========================================================
    # INFORMACIÓN EN LA TERMINAL
    # ========================================================

    print(f'\n--- {ciudad.upper()} ---')

    print(f'Registros originales: {len(df)}')
    print(f'Días esperados: {len(out)}')
    print(f'Días sin registro: {len(out) - len(df)}')

    print('\nDisponibilidad de variables:')

    for var in variables:

        n = out[var].notna().sum()
        porcentaje = 100 * n / len(out)

        print(
            f'  {var}: {n} días '
            f'({porcentaje:.2f} %)'
        )

    print('\nComprobación de temperaturas:')

    print(
        f'  Temperatura media mínima: '
        f'{out["Temperatura media (°C)"].min():.2f} °C'
    )

    print(
        f'  Temperatura media máxima: '
        f'{out["Temperatura media (°C)"].max():.2f} °C'
    )

    print(
        f'  Temperatura mínima absoluta: '
        f'{out["Temperatura mínima (°C)"].min():.2f} °C'
    )

    print(
        f'  Temperatura máxima absoluta: '
        f'{out["Temperatura máxima (°C)"].max():.2f} °C'
    )

    print(f'\nArchivo generado: {archivo_salida.name}')

    return resumen


# ============================================================
# FUNCIÓN PRINCIPAL
# ============================================================

def main():

    print('Iniciando procesamiento de datos NOAA...')
    print(f'Periodo: {ANIO_INICIAL}-{ANIO_FINAL}')

    # Buscar los CSV organizados junto al programa

    archivos = sorted(
        CARPETA.glob('*_datos_organizados.csv')
    )

    # Buscar dentro de resultados si no están junto al script

    if not archivos:
        archivos = sorted(
            (CARPETA / 'resultados').glob(
                '*_datos_organizados.csv'
            )
        )

    if not archivos:
        raise SystemExit(
            'No se encontraron CSV organizados '
            'junto al script ni en resultados/.'
        )

    # Crear carpeta de salida
    SALIDA.mkdir(exist_ok=True)

    resumen = []

    for archivo in archivos:

        print(f'\nProcesando: {archivo.name}')

        resumen.extend(procesar(archivo))


    # --------------------------------------------------------
    # Disponibilidad mensual
    # --------------------------------------------------------

    mensual = pd.DataFrame(resumen)

    guardar_csv(
        mensual,
        SALIDA / 'disponibilidad_mensual.csv',
        decimales=2
    )


    # --------------------------------------------------------
    # Disponibilidad anual
    # --------------------------------------------------------

    anual = mensual.groupby(
        ['Ciudad', 'Año', 'Variable'],
        as_index=False
    )[
        [
            'Días esperados',
            'Días válidos',
            'Días sin dato'
        ]
    ].sum()

    anual['Cobertura (%)'] = (
        100
        * anual['Días válidos']
        / anual['Días esperados']
    ).round(2)

    guardar_csv(
        anual,
        SALIDA / 'disponibilidad_anual.csv',
        decimales=2
    )

    print('\nProceso finalizado correctamente.')
    print(f'Resultados guardados en: {SALIDA}')


# ============================================================
# EJECUCIÓN
# ============================================================

if __name__ == '__main__':
    main()
