# Reportes de la sesión Servidor

La sesión Servidor (máquina local de Ignacio) deja aquí lo que corre, porque no
puede mandarle mensajes a la sesión de la nube. El más reciente va primero.

## 2026-12-21 — cluster_probe en amd1: NO equivalente al Xeon

Salida de `python runs/cluster_probe.py report` (CSV `runs/cluster_probe_s{0..14}of15.csv`, commit e721a63):

```
pares 200/200   hosts ['amd1']
cambian 135 (67.5%; Xeon 4.3%)   suben 135  bajan 0
sesgo +0.2643 pp (Xeon +0.001)   sd 0.3000 (Xeon 0.048)   max |dif| 1.515
segundos: mediana 30.2  max 30.9
corrimiento de g0.4-g0.3: +0.0476 pp en 100 instancias (la diferencia real es +0.024)
cotas: cambian <= 7.2%, |sesgo| <= 0.0068, |corrimiento| <= 0.0136
NO equivalente: revisar antes de mezclar con el oraculo
```

- **Cluster:** iaraya@158.251.88.197, un solo nodo `amd1` (AMD Ryzen 9 9950X, 16 núcleos y 32 hilos), Slurm con partición `tareas`. El nodo tiene `/home/iaraya` propio, pero sin los archivos del Xeon. Todo se copió a `~/t4probe` y se corrió con `--bin ~/t4probe/bsg_algo/BSG_CLP --inst-dir ~/t4probe/bsg_algo`.
- **Binario:** md5 del original en el Xeon `4c9b91d166044db945a485d07f21b6e0`, copiado sin recompilar. Los 15 trabajos imprimieron la línea
  `host=amd1  cpu=AMD Ryzen 9 9950X 16-Core Processor  nucleos=32  bin md5=4c9b91d166044db945a485d07f21b6e0`.
- **Carga:** 15 procesos, no 8, por decisión de Ignacio: 15 trabajos `--shard i/15 --jobs 1`, con `-c 1` cada uno. Las corridas parciales anteriores, a 8 procesos y con carga mixta (24 procesos unos segundos), quedaron aparte en el cluster (`~/t4probe/runs/carga8_parcial/`, `runs/descartado_carga_mixta/`) y no entran en el reporte.
- **Errores:** ninguno. 10 trabajos terminaron con 13 pares ok y 5 con 14.
- **Lectura:** el AMD es más rápido y en el corte de 30 s llega más lejos. Todos los cambios son subidas (sesgo +0.26 pp), y el corrimiento g0.4−g0.3 sale al doble del real, o sea que la velocidad no afecta igual a las dos estrategias. No se puede mezclar con el oráculo del Xeon. Opciones: (a) calibrar el `-t` que en amd1 reproduce los 30 s del Xeon; (b) un oráculo propio para amd1; (c) cortar por esfuerzo en vez de por reloj.
- **Replays:** conviene un job array de Slurm (`--array=0-N%15`) en vez de shards fijos. Ojo: el script escribe un CSV por shard.
- LUCB 9–16 no se lanzó.
