from pathlib import Path
import pandas as pd

CARPETA = Path(__file__).resolve().parent
SALIDA = CARPETA / 'resultados'

ANIO_INICIAL = None
ANIO_FINAL = None

COLUMNAS = {
    'STATION': 'Identificador de estación',
    'DATE': 'Fecha',
    'LATITUDE': 'Latitud (°)',
    'LONGITUDE': 'Longitud (°)',
    'ELEVATION': 'Altitud (m)',
    'NAME': 'Nombre de estación',
    'TEMP': 'Temperatura media (°F)',
    'TEMP_ATTRIBUTES': 'Número de observaciones de temperatura',
    'DEWP': 'Punto de rocío medio (°F)',
    'DEWP_ATTRIBUTES': 'Número de observaciones de punto de rocío',
    'SLP': 'Presión media al nivel del mar (hPa)',
    'SLP_ATTRIBUTES': 'Número de observaciones de presión al nivel del mar',
    'STP': 'Presión media de estación (hPa)',
    'STP_ATTRIBUTES': 'Número de observaciones de presión de estación',
    'VISIB': 'Visibilidad media (millas)',
    'VISIB_ATTRIBUTES': 'Número de observaciones de visibilidad',
    'WDSP': 'Velocidad media del viento (nudos)',
    'WDSP_ATTRIBUTES': 'Número de observaciones de viento',
    'MXSPD': 'Velocidad máxima sostenida del viento (nudos)',
    'GUST': 'Ráfaga máxima de viento (nudos)',
    'MAX': 'Temperatura máxima (°F)',
    'MAX_ATTRIBUTES': 'Indicador de temperatura máxima',
    'MIN': 'Temperatura mínima (°F)',
    'MIN_ATTRIBUTES': 'Indicador de temperatura mínima',
    'PRCP': 'Precipitación acumulada (pulgadas)',
    'PRCP_ATTRIBUTES': 'Indicador de precipitación',
    'SNDP': 'Espesor de nieve (pulgadas)',
    'FRSHTT': 'Indicadores de fenómenos meteorológicos (FRSHTT)',
}

def leer_archivos():
    tablas = []
    for archivo in sorted(CARPETA.iterdir()):
        if not archivo.is_file() or archivo.name.startswith('~$'):
            continue
        try:
            if archivo.suffix.lower() == '.csv':
                df = pd.read_csv(archivo, sep=None, engine='python', dtype=str, keep_default_na=False, encoding='utf-8-sig')
            elif archivo.suffix.lower() in ('.xlsx', '.xls'):
                df = pd.read_excel(archivo, dtype=str, keep_default_na=False)
            else:
                continue
            df.columns = df.columns.str.strip().str.upper()
            if not {'STATION', 'DATE', 'TEMP'}.issubset(df.columns):
                print(f'OMITIDO (no es GSOD): {archivo.name}')
                continue
            for col in df.columns:
                df[col] = df[col].str.strip()
            
            if 'FRSHTT' in df:
                df['FRSHTT'] = df['FRSHTT'].map(lambda x: x.zfill(6) if x.isdigit() else x)
            fechas = pd.to_datetime(df['DATE'], errors='coerce')
            validas = fechas.notna() & df['STATION'].ne('')
            if not validas.all():
                print(f'AVISO: {archivo.name}: {(~validas).sum()} filas sin fecha o estación válida, excluidas')
            df = df.loc[validas].copy()
            df['DATE'] = fechas.loc[validas].dt.normalize()
            df['Archivo de origen'] = archivo.name
            tablas.append(df)
            print(f'Leído: {archivo.name} ({len(df)} filas)')
        except Exception as error:
            print(f'ERROR al leer {archivo.name}: {error}')
    if not tablas:
        raise SystemExit('No se encontraron archivos GSOD válidos.')
    return pd.concat(tablas, ignore_index=True)


def nombre_estacion(codigo, grupo):
    nombre = ' '.join(grupo.get('NAME', pd.Series(dtype=str)).dropna().astype(str)).upper()
    if codigo == '40650099999' or 'BAGHDAD' in nombre or 'BAGDAD' in nombre:
        return 'Bagdad'
    if codigo == '40689099999' or 'BASRA' in nombre or 'BASRAH' in nombre or 'BASOR' in nombre:
        return 'Basora'
    return 'Estacion'


def cobertura(grupo, ciudad, codigo):
    filas = []
    primero = ANIO_INICIAL if ANIO_INICIAL is not None else grupo['DATE'].dt.year.min()
    ultimo = ANIO_FINAL if ANIO_FINAL is not None else grupo['DATE'].dt.year.max()
    for anio in range(int(primero), int(ultimo) + 1):
        calendario = pd.date_range(f'{anio}-01-01', f'{anio}-12-31')
        fechas = grupo.loc[grupo['DATE'].dt.year.eq(anio), 'DATE']
        faltan = calendario.difference(pd.DatetimeIndex(fechas.unique()))
        dias = len(calendario) - len(faltan)
        estado = 'Sin datos' if dias == 0 else ('Completo' if not len(faltan) else 'Incompleto')

        filas.append({
            'Ciudad': ciudad,
            'Identificador de estación': codigo,
            'Año': anio,
            'Días esperados': len(calendario),
            'Días con registro': dias,
            'Días sin registro': len(faltan),
            'Cobertura (%)': round(100 * dias / len(calendario), 2),
            'Estado': estado,
            'Fechas sin registro': ', '.join(
                faltan.strftime('%Y-%m-%d')
            )
        })

    return filas


def main():

    print('Iniciando organización de datos NOAA...')
    print(f'Carpeta de trabajo: {CARPETA}')

    # Crear carpeta de resultados
    SALIDA.mkdir(exist_ok=True)

    # Leer todos los archivos
    datos = leer_archivos()

    resumen_cobertura = []

    # Separar los datos por estación meteorológica
    for codigo, grupo in datos.groupby('STATION'):

        grupo = grupo.copy()
        ciudad = nombre_estacion(codigo, grupo)

        print(f'\nProcesando estación: {ciudad} ({codigo})')

        # Ordenar cronológicamente
        grupo = grupo.sort_values('DATE')

        # Añadir información temporal
        grupo['Año'] = grupo['DATE'].dt.year
        grupo['Mes'] = grupo['DATE'].dt.month
        grupo['Día'] = grupo['DATE'].dt.day

        # Identificar fechas duplicadas
        grupo['Fecha repetida'] = grupo.duplicated(
            subset=['DATE'], keep=False
        )

        # Calcular cobertura temporal
        resumen_cobertura.extend(
            cobertura(grupo, ciudad, codigo)
        )

        # Formatear las fechas
        grupo['DATE'] = grupo['DATE'].dt.strftime('%Y-%m-%d')

        # Cambiar los nombres de las columnas
        grupo = grupo.rename(columns=COLUMNAS)

        # Organizar el orden de las columnas
        orden = [
            'Fecha',
            'Año',
            'Mes',
            'Día',
            'Identificador de estación',
            'Nombre de estación',
            'Latitud (°)',
            'Longitud (°)',
            'Altitud (m)'
        ]

        orden = [col for col in orden if col in grupo.columns]

        resto = [
            col for col in grupo.columns
            if col not in orden
        ]

        grupo = grupo[orden + resto]

        # Guardar los datos organizados
        archivo_salida = SALIDA / f'{ciudad}_{codigo}_datos_organizados.csv'

        grupo.to_csv(
            archivo_salida,
            index=False,
            sep=';',
            encoding='utf-8-sig'
        )

        print(f'Archivo generado: {archivo_salida.name}')
        print(f'Número de registros: {len(grupo)}')
        print(f'Primer año: {grupo["Año"].min()}')
        print(f'Último año: {grupo["Año"].max()}')
        print(f'Registros con fecha repetida: {grupo["Fecha repetida"].sum()}')

    # Generar informe de cobertura temporal
    informe = pd.DataFrame(resumen_cobertura)

    informe.to_csv(
        SALIDA / 'cobertura_temporal.csv',
        index=False,
        sep=';',
        encoding='utf-8-sig'
    )

    # Mostrar los años que faltan
    print('\n--- AÑOS SIN DATOS ---')

    faltantes = informe[informe['Estado'] == 'Sin datos']

    if faltantes.empty:
        print('No faltan años completos dentro del periodo analizado.')
    else:
        print(faltantes[['Ciudad', 'Año']].to_string(index=False))

    # Mostrar los años incompletos
    print('\n--- AÑOS INCOMPLETOS ---')

    incompletos = informe[informe['Estado'] == 'Incompleto']

    if incompletos.empty:
        print('No hay años incompletos.')
    else:
        print(
            incompletos[
                ['Ciudad', 'Año', 'Días sin registro', 'Cobertura (%)']
            ].to_string(index=False)
        )

    print('\nProceso finalizado correctamente.')
    print(f'Resultados guardados en: {SALIDA}')


if __name__ == '__main__':
    main()
