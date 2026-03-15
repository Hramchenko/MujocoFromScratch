from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Dict, Iterable, Optional

import numpy as np


@dataclass
class TimedFrame:
    time: float
    frame: np.ndarray


class MultiCameraHistory:
    """
    Хранит историю кадров нескольких камер.

    Позволяет для каждой камеры получить:
      - текущий кадр
      - самый близкий "достаточно старый" кадр:
            current_time - past_time >= min_delta_sec
        то есть первый из конца истории, который не моложе нужного порога.
      - реальную разницу во времени dt = current_time - past_time

    Если такого старого кадра нет, возвращается самый ранний доступный кадр.
    """

    def __init__(
        self,
        camera_names: Iterable[str],
        history_sec: float,
        copy_frames: bool = True,
    ) -> None:
        """
        Args:
            camera_names:
                Список камер для хранения.
            history_sec:
                Сколько секунд истории держать.
                Лучше задавать с запасом больше, чем максимальный min_delta_sec.
            copy_frames:
                Копировать ли кадры при записи.
                Включай True, если рендер возвращает переиспользуемый буфер/view.
        """
        self.camera_names = list(camera_names)
        self.history_sec = float(history_sec)
        self.copy_frames = copy_frames

        self._buffers: Dict[str, deque[TimedFrame]] = {
            cam: deque() for cam in self.camera_names
        }

    def reset(self) -> None:
        for buf in self._buffers.values():
            buf.clear()

    def push(self, sim_time: float, frames: Dict[str, np.ndarray]) -> None:
        """
        Добавить кадры всех камер для момента sim_time.
        """
        sim_time = float(sim_time)

        for cam in self.camera_names:
            if cam not in frames:
                raise KeyError(f"Frame for camera '{cam}' is missing in push().")

            frame = frames[cam]
            if self.copy_frames:
                frame = np.array(frame, copy=True)

            self._buffers[cam].append(TimedFrame(time=sim_time, frame=frame))

        self._trim(current_time=sim_time)

    def _trim(self, current_time: float) -> None:
        """
        Удаляем слишком старые кадры, но оставляем минимум один.
        """
        min_time_to_keep = current_time - self.history_sec

        for buf in self._buffers.values():
            while len(buf) > 1 and buf[1].time < min_time_to_keep:
                buf.popleft()

    def get_current(self, camera_name: str) -> Optional[np.ndarray]:
        buf = self._buffers[camera_name]
        if not buf:
            return None
        return buf[-1].frame

    def get_past_frame_and_dt(
        self,
        camera_name: str,
        min_delta_sec: float,
        current_time: Optional[float] = None,
    ) -> tuple[Optional[np.ndarray], Optional[float]]:
        """
        Возвращает:
            past_frame, dt

        Где:
            dt = current_time - time(past_frame)

        Правило выбора past_frame:
            выбирается ближайший к текущему кадр, для которого
                dt >= min_delta_sec
            то есть самый "свежий", но уже достаточно старый.

        Если такого кадра нет:
            возвращается самый ранний доступный кадр.

        Если буфер пуст:
            (None, None)
        """
        buf = self._buffers[camera_name]
        if not buf:
            return None, None

        current_item = buf[-1]
        now = current_item.time if current_time is None else float(current_time)

        # Идём с конца к началу и ищем первый кадр,
        # который не меньше чем min_delta_sec назад.
        for item in reversed(buf):
            dt = now - item.time
            if dt >= min_delta_sec:
                return item.frame, dt

        # Если не нашли достаточно старого кадра,
        # берём самый ранний доступный.
        oldest = buf[0]
        return oldest.frame, now - oldest.time

    # def get_pair_and_dt(
    #     self,
    #     camera_name: str,
    #     min_delta_sec: float,
    #     current_time: Optional[float] = None,
    # ) -> tuple[Optional[np.ndarray], Optional[np.ndarray], Optional[float]]:
    #     """
    #     Возвращает:
    #         current_frame, past_frame, dt
    #     """
    #     buf = self._buffers[camera_name]
    #     if not buf:
    #         return None, None, None

    #     current_item = buf[-1]
    #     now = current_item.time if current_time is None else float(current_time)

    #     past_frame, dt = self.get_past_frame_and_dt(
    #         camera_name=camera_name,
    #         min_delta_sec=min_delta_sec,
    #         current_time=now,
    #     )
    #     return current_item.frame, past_frame, dt

    # def get_all_pairs_and_dt(
    #     self,
    #     min_delta_sec: float,
    #     current_time: Optional[float] = None,
    # ) -> Dict[str, tuple[Optional[np.ndarray], Optional[np.ndarray], Optional[float]]]:
    #     """
    #     Возвращает по всем камерам:
    #         {
    #             cam_name: (current_frame, past_frame, dt),
    #             ...
    #         }
    #     """
    #     out = {}
    #     for cam in self.camera_names:
    #         out[cam] = self.get_pair_and_dt(
    #             camera_name=cam,
    #             min_delta_sec=min_delta_sec,
    #             current_time=current_time,
    #         )
    #     return out