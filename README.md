# Laboratorio 4: Planning LLM

Grupo: VeryHardDeepLearning  
Integrantes:
- Mateo Llallire Meza

## Descripción

Solución para el Laboratorio 4: Planning LLM.

El objetivo es procesar escenarios de planificación virtual y generar un archivo JSON con:

- `assembly_task_id`
- `complexity_level`
- `target_action_sequence`

## Enfoque

La parte principal de la solución está en `student_agent.py`.

El agente identifica el dominio del escenario, extrae el estado inicial y la meta, y luego genera una secuencia de acciones usando planificación determinista sobre las reglas del problema.  
Se incluyen dos dominios principales:

- Bloques y relaciones `mount_node` / `unmount_node`
- Objetos con acciones `attack`, `overcome`, `feast` y `succumb`

El archivo `llm_engine.py` mantiene la configuración de `Qwen/Qwen3-8B` en modo determinista.

## Archivos

- `student_agent.py`: agente planificador.
- `llm_engine.py`: carga del modelo Qwen3-8B.
- `dev_test.py`: evaluación local con `Examples.json`.
- `submit.py`: generación del JSON final.
- `evaluator.py`: función de evaluación local.
- `requirements.txt`: dependencias.

## Ejecución en Colab

https://colab.research.google.com/drive/1G_i5c6Y5rSGP7ZbtdUwNXMi8i9cvqxzz?usp=sharing

Instalar dependencias:

```bash
pip install -U "transformers>=4.51.0" accelerate bitsandbytes sentencepiece
```

Probar con ejemplos:

```bash
python dev_test.py
```

Generar archivo final:

```bash
python submit.py
```

## Resultado local

Con `Examples.json`, la solución obtuvo:

```text
Puntaje Promedio en Desarrollo: 10.0 / 10.0
```

## Archivo de entrega

El JSON final debe contener los tres campos requeridos.  
`complexity_level` corresponde a la cantidad de acciones de `target_action_sequence`.
