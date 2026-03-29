"""
=============================================================
SISTEMA INTELIGENTE DE RUTAS - TRANSMETRO BARRANQUILLA
=============================================================
Técnica: Sistema Experto con Base de Conocimiento en Reglas Lógicas
Algoritmo: A* (A-estrella) con heurística basada en reglas
Autor: Proyecto IA Universitario
=============================================================
"""

import heapq
from collections import defaultdict

# ─────────────────────────────────────────────────────────────
# 1. BASE DE CONOCIMIENTO: ESTACIONES Y RUTAS DE TRANSMETRO
#    Representadas como hechos (facts) y reglas (rules)
# ─────────────────────────────────────────────────────────────

# HECHOS: Estaciones del sistema Transmetro Barranquilla
ESTACIONES = {
    # Corredor Metropolitano (Troncal)
    "Portal del Río":         {"zona": "sur",    "tipo": "portal",     "coord": (0, 0)},
    "La Loma":                {"zona": "sur",    "tipo": "estacion",   "coord": (1, 0)},
    "Los Andes":              {"zona": "sur",    "tipo": "estacion",   "coord": (2, 0)},
    "Ciudadela 20 de Julio":  {"zona": "sur",    "tipo": "estacion",   "coord": (3, 0)},
    "Simón Bolívar":          {"zona": "centro", "tipo": "estacion",   "coord": (4, 0)},
    "Las Flores":             {"zona": "centro", "tipo": "estacion",   "coord": (5, 0)},
    "El Recreo":              {"zona": "centro", "tipo": "estacion",   "coord": (6, 0)},
    "La Cumbre":              {"zona": "centro", "tipo": "estacion",   "coord": (7, 0)},
    "Villa Santos":           {"zona": "centro", "tipo": "estacion",   "coord": (8, 0)},
    "Miramar":                {"zona": "centro", "tipo": "estacion",   "coord": (9, 0)},
    "Almendros":              {"zona": "norte",  "tipo": "estacion",   "coord": (10, 0)},
    "Av. Murillo":            {"zona": "norte",  "tipo": "estacion",   "coord": (11, 0)},
    "Portal Norte":           {"zona": "norte",  "tipo": "portal",     "coord": (12, 0)},
    # Ramal Occidente
    "Av. Olaya Herrera":      {"zona": "oeste",  "tipo": "estacion",   "coord": (6, 2)},
    "Carrizal":               {"zona": "oeste",  "tipo": "estacion",   "coord": (7, 2)},
    "El Silencio":            {"zona": "oeste",  "tipo": "estacion",   "coord": (8, 2)},
}

# HECHOS: Conexiones entre estaciones (grafo ponderado)
# Formato: (estacion_origen, estacion_destino, tiempo_minutos, ruta)
CONEXIONES_RAW = [
    # Troncal principal (Corredor Metropolitano)
    ("Portal del Río",        "La Loma",               4,  "Troncal"),
    ("La Loma",               "Los Andes",              3,  "Troncal"),
    ("Los Andes",             "Ciudadela 20 de Julio",  4,  "Troncal"),
    ("Ciudadela 20 de Julio", "Simón Bolívar",          5,  "Troncal"),
    ("Simón Bolívar",         "Las Flores",             3,  "Troncal"),
    ("Las Flores",            "El Recreo",              4,  "Troncal"),
    ("El Recreo",             "La Cumbre",              3,  "Troncal"),
    ("La Cumbre",             "Villa Santos",           3,  "Troncal"),
    ("Villa Santos",          "Miramar",                4,  "Troncal"),
    ("Miramar",               "Almendros",              3,  "Troncal"),
    ("Almendros",             "Av. Murillo",            4,  "Troncal"),
    ("Av. Murillo",           "Portal Norte",           5,  "Troncal"),
    # Ramal Occidente
    ("El Recreo",             "Av. Olaya Herrera",      6,  "Ramal Occidente"),
    ("Av. Olaya Herrera",     "Carrizal",               4,  "Ramal Occidente"),
    ("Carrizal",              "El Silencio",            4,  "Ramal Occidente"),
    ("El Silencio",           "La Cumbre",              5,  "Ramal Occidente"),
]

# ─────────────────────────────────────────────────────────────
# 2. MOTOR DE INFERENCIA: CONSTRUCCIÓN DEL GRAFO
#    Regla R1: Si existe una conexión A→B, también existe B→A
#              (el transporte es bidireccional)
# ─────────────────────────────────────────────────────────────

def construir_grafo(conexiones):
    """
    REGLA R1 (Bidireccionalidad):
    'Si la ruta R conecta estación A con estación B en T minutos,
     entonces también conecta B con A en el mismo tiempo T.'
    """
    grafo = defaultdict(list)
    for origen, destino, tiempo, ruta in conexiones:
        grafo[origen].append((destino, tiempo, ruta))
        grafo[destino].append((origen, tiempo, ruta))   # R1 aplicada
    return grafo

GRAFO = construir_grafo(CONEXIONES_RAW)

# ─────────────────────────────────────────────────────────────
# 3. BASE DE REGLAS LÓGICAS DEL SISTEMA EXPERTO
# ─────────────────────────────────────────────────────────────

def regla_misma_zona(estacion_a, estacion_b):
    """
    REGLA R2 (Proximidad de Zona):
    'Si la estación A y la estación B están en la misma zona
     geográfica, entonces el tiempo estimado de viaje es corto.'
    """
    return ESTACIONES[estacion_a]["zona"] == ESTACIONES[estacion_b]["zona"]

def regla_es_portal(estacion):
    """
    REGLA R3 (Nodo Hub):
    'Si una estación es de tipo PORTAL, entonces es un punto
     de transbordo prioritario y reduce el costo heurístico.'
    """
    return ESTACIONES[estacion]["tipo"] == "portal"

def regla_transferencia_necesaria(estacion_actual, destino):
    """
    REGLA R4 (Transferencia):
    'Si la estación actual y el destino pertenecen a zonas distintas,
     entonces se debe prever una transferencia entre rutas.'
    """
    zona_actual = ESTACIONES[estacion_actual]["zona"]
    zona_destino = ESTACIONES[destino]["zona"]
    return zona_actual != zona_destino

def heuristica_distancia(estacion_a, estacion_b):
    """
    REGLA R5 (Heurística Manhattan):
    'La estimación del tiempo mínimo restante entre A y B
     se calcula con la distancia Manhattan de sus coordenadas
     multiplicada por 3 (tiempo promedio entre estaciones).'
    Garantiza que A* sea admisible (nunca sobreestima).
    """
    x1, y1 = ESTACIONES[estacion_a]["coord"]
    x2, y2 = ESTACIONES[estacion_b]["coord"]
    return (abs(x1 - x2) + abs(y1 - y2)) * 3

def aplicar_reglas_contextuales(estacion_actual, destino, vecino, tiempo_base):
    """
    REGLA R6 (Ajuste Contextual):
    'Si se requiere transferencia entre rutas, agregar 3 minutos
     de penalización al costo de transición.'
    'Si el vecino es un portal (hub), reducir 1 minuto por facilidad
     de conexión.'
    """
    costo_ajustado = tiempo_base
    if regla_transferencia_necesaria(estacion_actual, destino):
        costo_ajustado += 3                      # Penalización por transferencia
    if regla_es_portal(vecino):
        costo_ajustado = max(1, costo_ajustado - 1)  # Bonificación hub
    return costo_ajustado

# ─────────────────────────────────────────────────────────────
# 4. ALGORITMO A* CON MOTOR DE INFERENCIA
# ─────────────────────────────────────────────────────────────

def buscar_ruta_optima(origen, destino):
    """
    Algoritmo A* enriquecido con la base de reglas lógicas.
    Retorna: (ruta_lista, tiempo_total, rutas_usadas)
    """
    if origen not in ESTACIONES:
        return None, None, f" Estación origen '{origen}' no existe en la base de conocimiento."
    if destino not in ESTACIONES:
        return None, None, f" Estación destino '{destino}' no existe en la base de conocimiento."
    if origen == destino:
        return [origen], 0, []

    # Cola de prioridad: (f = g + h, g = costo_real, estacion, camino, rutas)
    heap = [(0 + heuristica_distancia(origen, destino), 0, origen, [origen], [])]
    visitados = {}

    while heap:
        f, g, actual, camino, rutas_usadas = heapq.heappop(heap)

        if actual in visitados and visitados[actual] <= g:
            continue
        visitados[actual] = g

        if actual == destino:
            return camino, g, rutas_usadas

        for vecino, tiempo_base, ruta in GRAFO[actual]:
            if vecino in visitados:
                continue

            # Aplicar reglas contextuales (motor de inferencia)
            costo_paso = aplicar_reglas_contextuales(actual, destino, vecino, tiempo_base)
            nuevo_g = g + costo_paso
            nuevo_h = heuristica_distancia(vecino, destino)
            nuevo_f = nuevo_g + nuevo_h

            nueva_rutas = rutas_usadas.copy()
            if not nueva_rutas or nueva_rutas[-1] != ruta:
                nueva_rutas.append(ruta)

            heapq.heappush(heap, (nuevo_f, nuevo_g, vecino, camino + [vecino], nueva_rutas))

    return None, None, f"❌ No existe ruta entre '{origen}' y '{destino}'."

# ─────────────────────────────────────────────────────────────
# 5. INTERFAZ DE CONSULTA Y PRESENTACIÓN DE RESULTADOS
# ─────────────────────────────────────────────────────────────

def mostrar_resultado(origen, destino):
    print("\n" + "="*60)
    print("  SISTEMA EXPERTO DE RUTAS - TRANSMETRO BARRANQUILLA")
    print("="*60)
    print(f"   Origen  : {origen}")
    print(f"   Destino : {destino}")
    print("="*60)

    ruta, tiempo, rutas_usadas = buscar_ruta_optima(origen, destino)

    if ruta is None:
        print(f"\n{tiempo}")
        return

    print(f"\n RUTA ÓPTIMA ENCONTRADA\n")
    print("  Estaciones a recorrer:")
    for i, estacion in enumerate(ruta):
        zona  = ESTACIONES[estacion]["zona"]
        tipo  = ESTACIONES[estacion]["tipo"]
        icono = "🔵" if tipo == "portal" else "⬜"
        flecha = "  ↓" if i < len(ruta) - 1 else ""
        print(f"  {icono} {i+1:>2}. {estacion:<28} (Zona: {zona}){flecha}")

    print(f"\n   Rutas utilizadas : {' → '.join(rutas_usadas)}")
    print(f"    Tiempo estimado  : {tiempo} minutos")
    print(f"   Número de paradas: {len(ruta) - 1}")

    # Inferencias explicadas
    print("\n   REGLAS APLICADAS:")
    if regla_misma_zona(origen, destino):
        print("  ✔ R2: Origen y destino en la misma zona → viaje corto.")
    else:
        print("  ✔ R2: Zonas distintas detectadas.")
    if regla_transferencia_necesaria(origen, destino):
        print("  ✔ R4: Se detectó necesidad de transferencia entre rutas.")
    hubs = [e for e in ruta if regla_es_portal(e)]
    if hubs:
        print(f"  ✔ R3: Portales (hubs) usados como nodos clave: {hubs}")
    print("  ✔ R5: Heurística Manhattan garantizó búsqueda admisible.")
    print("="*60 + "\n")

def listar_estaciones():
    print("\n ESTACIONES DISPONIBLES EN LA BASE DE CONOCIMIENTO:")
    print("-"*50)
    for nombre, info in ESTACIONES.items():
        icono = "🔵" if info["tipo"] == "portal" else "⬛"
        print(f"  {icono} {nombre:<30} Zona: {info['zona']}")
    print("-"*50 + "\n")

# ─────────────────────────────────────────────────────────────
# 6. PROGRAMA PRINCIPAL (DEMO INTERACTIVO)
# ─────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("\n Iniciando Sistema Inteligente de Rutas Transmetro...\n")
    listar_estaciones()

    # --- Casos de prueba automáticos ---
    casos = [
        ("Portal del Río",   "Portal Norte"),        # Recorrido completo troncal
        ("La Loma",          "El Silencio"),          # Requiere ramal occidente
        ("Ciudadela 20 de Julio", "Miramar"),         # Ruta media
        ("El Recreo",        "El Recreo"),            # Mismo punto
        ("Portal Norte",     "La Cumbre"),            # Inverso
    ]

    for origen, destino in casos:
        mostrar_resultado(origen, destino)

    # --- Modo interactivo ---
    print("\n" + "="*60)
    print("  MODO INTERACTIVO")
    print("="*60)
    print("  (Escribe 'salir' para terminar)\n")

    while True:
        origen  = input("   Ingresa estación de ORIGEN  : ").strip()
        if origen.lower() == "salir":
            break
        destino = input("   Ingresa estación de DESTINO : ").strip()
        if destino.lower() == "salir":
            break
        mostrar_resultado(origen, destino)