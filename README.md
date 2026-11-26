# go2_slam_localization — ROS 2 Humble 3D SLAM & Real-Time Localization для Unitree Go2

Полный воспроизводимый пайплайн SLAM и локализации в реальном времени для записанных `.mcap` росбагов робота-собаки Unitree Go2 (`bag_for_mapping`, `bag_for_localization` из [ivr0ma/hackathon](https://github.com/ivr0ma/hackathon)).

---

## 1. Архитектура пайплайна и особенности реальных данных

По инспекции росбагов `bag_for_mapping` (121.08 с, петля 42.2 м) и `bag_for_localization` (109.87 с, динамическое окружение, резкие манёвры) учтены следующие критические особенности сенсоров:

1. **Отсутствие `/tf` и `/tf_static` в багах, смещение часов на +80.82 с**:
   - `header.stamp` сенсоров отстаёт от времени записи MCAP (`/clock`) на `~80.823 с` (`~80.895 с` для `/utlidar/cloud`, т.к. заголовок облака соответствует началу 75 мс развёртки).
   - Узел `sync_calib_node` выравнивает все метки к `/clock` с сохранением точных межсенсорных $\Delta t$ и публикует статическое дерево TF (`base_link → utlidar_lidar / utlidar_imu / imu_link / laser_frame`).
2. **Неоткалиброванный IMU и геометрия лидара L1**:
   - Точный трансформ `T_base_lidar`: `t=[0.28216, 0.0, -0.02467]`, `rpy=[3.141593, 0.261593, -3.141593]` (восстановлен по соответствию `/utlidar/cloud` ↔ `/utlidar/cloud_base`).
   - Внутренний IMU лидара (`/utlidar/imu`, 250 Гц) повёрнут на `-121.9°` по оси Z внутри корпуса и наклонён вместе с лидаром; матрица `imu_extrinsic_R` задана в `config/go2_pipeline.yaml`, а гироскопический дрейф и масштаб гравитации оцениваются автоматически на стартовом неподвижном участке (`calib_duration_sec: 0.85`).
3. **Разреженный 4D-лидар + деградация в коридорах + проскальзывание лап**:
   - `sync_calib_node` удаляет отражения от корпуса робота, выполняет непрерывный дескьюинг по полям `time` (0..0.075 с) и детектирует проскальзывание по `/lowstate` (`foot_force`) и расхождению угловой скорости одометрии с гироскопом.
   - `lio_iekf_node` (18-DOF error-state iEKF) объединяет IMU (250 Гц), кинематическую одометрию (150 Гц) и point-to-plane сканы (14 Гц) с демпфированием вырожденных собственных направлений матрицы Фишера в длинных коридорах и возле окон.
4. **Граф поз GTSAM + Scan Context + ICP + удаление людей**:
   - `gtsam_pose_graph_node` строит граф поз на `gtsam::ISAM2`, находит петли через `ScanContext` + 3D ICP с робастной функцией потерь Коши, удаляет динамические объекты (людей) трассировкой лучей в воксельной сетке и сохраняет 3D-карту (`map_3d.pcd`), 2D-карту (`map_2d.pgm/.yaml`), базу дескрипторов (`keyframes_sc.txt`) и траекторию (`trajectory_slam.tum`).
5. **Локализация в реальном времени**:
   - Основной 3D-режим: `ndt_localization_node` (глобальная инициализация через Scan Context + 3D NDT + ICP-доводка + отбрасывание динамических точек людей + публикация `/localization/latency_ms`).
   - Резервный 2D-режим (из предустановленных в образе пакетов): `slam_toolbox` + `nav2_amcl` + `robot_localization` (`ekf_node`) + `pointcloud_to_laserscan`.

*(Примечание: топики камеры в предоставленных `.mcap` файлах отсутствуют, поэтому резервирование в вырожденных коридорах реализовано через слияние IMU + кинематической одометрии с собственным анализом матрицы Фишера).*

---

## 2. Зависимости (apt + pip)

Внутри контейнера из [ivr0ma/hackathon](https://github.com/ivr0ma/hackathon) (`Ubuntu 22.04 + ROS 2 Humble`) базовые пакеты (`nav2`, `slam-toolbox`, `robot-localization`, `pcl-ros`, `pointcloud-to-laserscan`, `unitree_go`) уже установлены. Доустановите GTSAM и зависимости бенчмарка:

```bash
apt-get update && apt-get install -y --no-install-recommends \
  ros-humble-gtsam \
  ros-humble-pcl-conversions \
  ros-humble-tf2-eigen \
  ros-humble-tf2-geometry-msgs \
  python3-psutil \
  python3-yaml
```

Опционально для расчёта метрик ATE / RPE (`evo`):

```bash
pip3 install --no-cache-dir evo
```

---

## 3. Сборка (`colcon build`)

Поместите пакет `go2_slam_localization` в `/ros2_ws/src/go2_slam_localization` (на хосте это `ros2_ws/src/go2_slam_localization`):

```bash
source /opt/ros/humble/setup.bash
source /opt/unitree_msgs/setup.bash
cd /ros2_ws
colcon build --packages-select go2_slam_localization --cmake-args -DCMAKE_BUILD_TYPE=Release
source /ros2_ws/install/setup.bash
```

---

## 4. Запуск: Mapping → Save Map → Localization

### Подготовка каталога с багами и картами

```bash
mkdir -p /ros2_ws/maps/go2_room
# Проверка путей к .mcap багам:
find /ros2_ws -name metadata.yaml
```

### Шаг 1. Построение 3D и 2D карт (Mapping)

**Терминал 1** (запуск SLAM-пайплайна и RViz2):

```bash
source /ros2_ws/install/setup.bash
ros2 launch go2_slam_localization mapping.launch.py \
  use_sim_time:=true \
  use_rviz:=true \
  map_save_dir:=/ros2_ws/maps/go2_room
```

**Терминал 2** (воспроизведение `bag_for_mapping` с публикацией `/clock`):

```bash
source /opt/ros/humble/setup.bash
source /opt/unitree_msgs/setup.bash
ros2 bag play /ros2_ws/bag_for_mapping/bag_for_mapping --clock 100 --rate 1.0
```

*(Опционально в Терминале 3 для записи траекторий под `evo`)*:
```bash
ros2 run go2_slam_localization save_trajectory_evo.py --ros-args -p use_sim_time:=true
```

### Шаг 2. Сохранение карты

После завершения проигрывания бага сохраните карту сервисом (или просто остановите `mapping.launch.py` по `Ctrl+C` — при `save_on_shutdown: true` артефакты сохраняются автоматически):

```bash
ros2 service call /slam/save_map std_srvs/srv/Trigger {}
ls -lh /ros2_ws/maps/go2_room
# Ожидаемые файлы: map_3d.pcd, map_2d.pgm, map_2d.yaml, keyframes_sc.txt, trajectory_slam.tum
```

### Шаг 3. Локализация в реальном времени (3D NDT + Scan Context) + бенчмарк

**Терминал 1** (запуск локализации на сохранённой карте):

```bash
source /ros2_ws/install/setup.bash
ros2 launch go2_slam_localization localization.launch.py \
  use_sim_time:=true \
  use_rviz:=true \
  map_dir:=/ros2_ws/maps/go2_room
```

**Терминал 2** (замер задержки на каждый кадр в CSV):

```bash
source /ros2_ws/install/setup.bash
ros2 run go2_slam_localization benchmark_localization.py \
  --mode ndt \
  --output /ros2_ws/maps/go2_room/localization_benchmark_ndt.csv \
  --ros-args -p use_sim_time:=true
```

**Терминал 3** (проигрывание `bag_for_localization` в реальном времени):

```bash
source /opt/ros/humble/setup.bash
source /opt/unitree_msgs/setup.bash
ros2 bag play /ros2_ws/bag_for_localization/bag_for_localization --clock 100 --rate 1.0
```

После окончания бага нажмите `Ctrl+C` в терминале бенчмарка — скрипт выведет статистику (mean / median / p95 / p99 мс и долю кадров в бюджете 14 Гц) и сохранит CSV.

---

## 5. Альтернативный 2D-режим (`slam_toolbox` + `nav2_amcl`)

```bash
# Mapping 2D:
ros2 launch go2_slam_localization mapping_2d_slam_toolbox.launch.py use_sim_time:=true
# Сохранить карту 2D:
ros2 run nav2_map_server map_saver_cli -f /ros2_ws/maps/go2_room/map_2d

# Localization 2D (AMCL + robot_localization EKF):
ros2 launch go2_slam_localization localization_2d_amcl.launch.py \
  use_sim_time:=true \
  map_yaml:=/ros2_ws/maps/go2_room/map_2d.yaml
# Бенчмарк AMCL:
ros2 run go2_slam_localization benchmark_localization.py \
  --mode amcl \
  --output /ros2_ws/maps/go2_room/localization_benchmark_amcl.csv
```

---

## 6. Запись итогового `.bag` и расчёт метрик `evo`

```bash
# Запись результатов работы в .bag для сдачи кейса:
ros2 bag record -s mcap -o /ros2_ws/maps/go2_result_bag \
  /tf /tf_static /slam/map_3d /map /slam/path \
  /localization/pose /localization/odom /localization/path \
  /localization/aligned_scan /localization/dynamic_points /localization/latency_ms

# Оценка ATE / RPE:
evo_ape tum /ros2_ws/maps/go2_room/trajectories/kinematic_odom.tum \
            /ros2_ws/maps/go2_room/trajectories/lio_iekf.tum -a -p
evo_rpe tum /ros2_ws/maps/go2_room/trajectories/kinematic_odom.tum \
            /ros2_ws/maps/go2_room/trajectories/lio_iekf.tum -a -p
```
