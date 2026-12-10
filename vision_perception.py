# Copyright 2026 DeepMind Technologies Limited
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Pure-RGB offscreen perception for Vision-Only kitchen cleanup."""

from __future__ import annotations

import dataclasses
from typing import Sequence

import cv2
import kitchen_scene
import mujoco
import numpy as np

SCAN_Q = np.array([1.18, -0.55, 0.0, -2.25, 0.0, 1.72, 0.785], dtype=np.float64)


@dataclasses.dataclass(frozen=True)
class DetectedObject:
  """3D pose and 2D bounding box localized purely from RGB pixels."""

  name: str
  pos: np.ndarray
  yaw: float
  bbox: tuple[int, int, int, int]
  area_px: float


def camera_intrinsics_and_extrinsics(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    cam_name: str,
    width: int,
    height: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
  """Computes pinhole K and OpenCV-convention T_world_cam = (R_wc, t_wc)."""
  fovy_rad = np.deg2rad(float(model.camera(cam_name).fovy[0]))
  fy = 0.5 * float(height) / np.tan(0.5 * fovy_rad)
  fx = fy
  cx = 0.5 * float(width - 1)
  cy = 0.5 * float(height - 1)
  k_mat = np.array(
      [[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float64
  )
  r_mj = data.camera(cam_name).xmat.reshape(3, 3).copy()
  r_wc = r_mj @ np.diag([1.0, -1.0, -1.0])
  t_wc = data.camera(cam_name).xpos.copy()
  return k_mat, r_wc, t_wc


def project_pixel_to_plane(
    u: float,
    v: float,
    k_mat: np.ndarray,
    r_wc: np.ndarray,
    t_wc: np.ndarray,
    z_plane: float,
) -> np.ndarray:
  """Intersects a calibrated camera pixel ray with horizontal plane z = z_plane."""
  d_cam = np.linalg.solve(k_mat, np.array([u, v, 1.0], dtype=np.float64))
  d_w = r_wc @ d_cam
  denom = d_w[2] if abs(d_w[2]) > 1e-6 else -1.0
  s = (z_plane - float(t_wc[2])) / float(denom)
  return t_wc + s * d_w


def ray_plane_contour_pose(
    mask: np.ndarray,
    k_mat: np.ndarray,
    r_wc: np.ndarray,
    t_wc: np.ndarray,
    z_plane: float,
    min_area_px: float = 40.0,
    prefer_center: tuple[float, float] | None = None,
) -> tuple[np.ndarray, float, float, tuple[int, int, int, int]] | None:
  """Localizes 3D centroid and principal yaw from a binary foreground mask."""
  contours, _ = cv2.findContours(
      mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
  )
  best = None
  best_score = -1e9
  for cnt in contours:
    area = float(cv2.contourArea(cnt))
    if area < min_area_px:
      continue
    m = cv2.moments(cnt)
    if m['m00'] < 1e-3:
      continue
    u = float(m['m10'] / m['m00'])
    v = float(m['m01'] / m['m00'])
    if prefer_center is not None:
      dist = float(np.hypot(u - prefer_center[0], v - prefer_center[1]))
      score = area - 4.0 * dist
    else:
      score = area
    if score > best_score:
      best_score = score
      best = (cnt, area, u, v)

  if best is None:
    return None

  cnt, area, u, v = best
  x, y, w, h = cv2.boundingRect(cnt)
  pos_3d = project_pixel_to_plane(u, v, k_mat, r_wc, t_wc, z_plane)

  yaw_rad = 0.0
  pts = cnt.reshape(-1, 2).astype(np.float64)
  if len(pts) >= 5:
    centered = pts - pts.mean(axis=0)
    cov = np.cov(centered.T)
    eigvals, eigvecs = np.linalg.eigh(cov)
    minor = max(float(eigvals[0]), 1e-6)
    major = max(float(eigvals[1]), 1e-6)
    if np.sqrt(major / minor) >= 1.45:
      axis = eigvecs[:, 1]
      p2 = project_pixel_to_plane(
          u + 12.0 * axis[0], v + 12.0 * axis[1], k_mat, r_wc, t_wc, z_plane
      )
      yaw_rad = float(np.arctan2(p2[1] - pos_3d[1], p2[0] - pos_3d[0]))

  return pos_3d, yaw_rad, area, (int(x), int(y), int(w), int(h))


class VisionLocalizer:
  """Pure-RGB overhead + wrist visual localizer using calibrated ray-plane projection."""

  def __init__(self, model: mujoco.MjModel) -> None:
    self.model = model
    self.top_w = 640
    self.top_h = 480
    self.wrist_w = 320
    self.wrist_h = 240
    self._top_renderer = mujoco.Renderer(
        model, height=self.top_h, width=self.top_w
    )
    self._wrist_renderer = mujoco.Renderer(
        model, height=self.wrist_h, width=self.wrist_w
    )
    self._top_world_xy: tuple[np.ndarray, np.ndarray] | None = None

  def close(self) -> None:
    self._top_renderer.close()
    self._wrist_renderer.close()

  def _render_rgb(self, data: mujoco.MjData, cam_name: str) -> np.ndarray:
    if cam_name == 'top_down':
      self._top_renderer.update_scene(data, camera='top_down')
      return self._top_renderer.render().copy()
    self._wrist_renderer.update_scene(data, camera=cam_name)
    return self._wrist_renderer.render().copy()

  def _ensure_top_world_grid(self, data: mujoco.MjData) -> tuple[np.ndarray, np.ndarray]:
    """Precomputes countertop-plane (xw, yw) for every pixel of static top_down cam."""
    if self._top_world_xy is not None:
      return self._top_world_xy
    k_mat, r_wc, t_wc = camera_intrinsics_and_extrinsics(
        self.model, data, 'top_down', self.top_w, self.top_h
    )
    uu, vv = np.meshgrid(
        np.arange(self.top_w, dtype=np.float64),
        np.arange(self.top_h, dtype=np.float64),
    )
    ones = np.ones_like(uu)
    pix = np.stack([uu, vv, ones], axis=0).reshape(3, -1)
    d_cam = np.linalg.solve(k_mat, pix)
    d_w = r_wc @ d_cam
    s = (kitchen_scene.COUNTER_Z - float(t_wc[2])) / d_w[2]
    xw = (t_wc[0] + s * d_w[0]).reshape(self.top_h, self.top_w)
    yw = (t_wc[1] + s * d_w[1]).reshape(self.top_h, self.top_w)
    self._top_world_xy = (xw, yw)
    return self._top_world_xy

  def _roi_masks(
      self, data: mujoco.MjData
  ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    xw, yw = self._ensure_top_world_grid(data)
    active_roi = (
        (xw >= 0.17) & (xw <= 0.49) & (yw >= -0.29) & (yw <= 0.30)
    ).astype(np.uint8) * 255
    sponge_roi = (
        (xw >= 0.45) & (xw <= 0.65) & (yw >= -0.34) & (yw <= -0.15)
    ).astype(np.uint8) * 255
    crumb_roi = (
        (xw >= 0.21) & (xw <= 0.48) & (yw >= -0.31) & (yw <= 0.04)
    ).astype(np.uint8) * 255
    return active_roi, sponge_roi, crumb_roi

  @staticmethod
  def _hsv_masks(rgb: np.ndarray) -> dict[str, np.ndarray]:
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    h, s, v = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    r_ch = rgb[:, :, 0].astype(np.int16)
    b_ch = rgb[:, :, 2].astype(np.int16)

    red = (((h <= 4) | (h >= 172)) & (s >= 135) & (v >= 80)).astype(np.uint8) * 255
    yellow = ((h >= 19) & (h <= 34) & (s >= 135) & (v >= 135)).astype(np.uint8) * 255
    green = ((h >= 48) & (h <= 84) & (s >= 85) & (v >= 70)).astype(np.uint8) * 255
    cyan = ((h >= 82) & (h <= 99) & (s >= 90) & (v >= 110)).astype(np.uint8) * 255
    blue = ((h >= 100) & (h <= 128) & (s >= 90) & (v >= 75)).astype(np.uint8) * 255
    # Cool neutral white/silver (R - B <= 10) ignores warm beige countertop completely.
    white = ((v >= 180) & ((r_ch - b_ch) <= 10) & (s <= 45)).astype(np.uint8) * 255
    # Orange-terracotta (soup_bowl residue / coffee_mug body)
    terracotta = ((h >= 4) & (h <= 16) & (s >= 110) & (v >= 85) & (v <= 245)).astype(np.uint8) * 255
    # Warm tan/brown (crumbs, spice_jar, crumpled_trash)
    brown = ((h >= 11) & (h <= 24) & (s >= 75) & (v >= 75) & (v <= 230)).astype(np.uint8) * 255

    return {
        'red': red,
        'yellow': yellow,
        'green': green,
        'cyan': cyan,
        'blue': blue,
        'white': white,
        'terracotta': terracotta,
        'brown': brown,
    }

  def _detect_red_item(
      self,
      item: kitchen_scene.KitchenItemSpec,
      red_mask: np.ndarray,
      white_mask: np.ndarray,
      k_mat: np.ndarray,
      r_wc: np.ndarray,
      t_wc: np.ndarray,
      prefer_center: tuple[float, float] | None = None,
  ) -> DetectedObject | None:
    """Distinguishes soda_can_red (silver top + thin red rim, or tipped red) vs condiment_ketchup."""
    if item.name == 'condiment_ketchup':
      closed = cv2.morphologyEx(
          red_mask, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8)
      )
      contours, _ = cv2.findContours(
          closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
      )
      best_mask = None
      best_score = -1e9
      for cnt in contours:
        area = float(cv2.contourArea(cnt))
        if area < 80.0:
          continue
        cnt_mask = np.zeros_like(red_mask)
        cv2.drawContours(cnt_mask, [cnt], -1, 255, -1)
        red_px = float(np.count_nonzero(red_mask & cnt_mask))
        x, y, w, h = cv2.boundingRect(cnt)
        aspect = max(w, h) / max(1.0, min(w, h))
        if aspect >= 1.45 or red_px < 70.0:
          continue
        m = cv2.moments(cnt)
        u = float(m['m10'] / max(m['m00'], 1e-3))
        v = float(m['m01'] / max(m['m00'], 1e-3))
        score = red_px
        if prefer_center is not None:
          score -= 4.0 * float(np.hypot(u - prefer_center[0], v - prefer_center[1]))
        if score > best_score:
          best_score = score
          best_mask = cnt_mask
      if best_mask is None:
        return None
      res = ray_plane_contour_pose(
          best_mask,
          k_mat,
          r_wc,
          t_wc,
          kitchen_scene.COUNTER_Z + item.half_height,
          min_area_px=60.0,
          prefer_center=prefer_center,
      )
      return DetectedObject(item.name, res[0], res[1], res[3], res[2]) if res else None

    # soda_can_red: either elongated red cylinder (tipped) OR silver/white disc touching red pixels.
    red_closed = cv2.morphologyEx(
        red_mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8)
    )
    red_cnts, _ = cv2.findContours(
        red_closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    for cnt in red_cnts:
      area = float(cv2.contourArea(cnt))
      if area < 90.0:
        continue
      x, y, w, h = cv2.boundingRect(cnt)
      if max(w, h) / max(1.0, min(w, h)) >= 1.45:
        cnt_mask = np.zeros_like(red_mask)
        cv2.drawContours(cnt_mask, [cnt], -1, 255, -1)
        res = ray_plane_contour_pose(
            cnt_mask,
            k_mat,
            r_wc,
            t_wc,
            kitchen_scene.COUNTER_Z + item.half_height,
            min_area_px=80.0,
            prefer_center=prefer_center,
        )
        if res is not None:
          return DetectedObject(item.name, res[0], res[1], res[3], res[2])

    # Upright soda_can_red: silver top disc bordered by red pixels.
    red_dil = cv2.dilate(red_mask, np.ones((9, 9), np.uint8))
    w_closed = cv2.morphologyEx(
        white_mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8)
    )
    w_cnts, _ = cv2.findContours(
        w_closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    best_mask = None
    best_score = -1e9
    for cnt in w_cnts:
      area = float(cv2.contourArea(cnt))
      if area < 80.0:
        continue
      cnt_mask = np.zeros_like(white_mask)
      cv2.drawContours(cnt_mask, [cnt], -1, 255, -1)
      red_touch = float(np.count_nonzero(red_dil & cnt_mask))
      if red_touch < 6.0:
        continue
      m = cv2.moments(cnt)
      u = float(m['m10'] / max(m['m00'], 1e-3))
      v = float(m['m01'] / max(m['m00'], 1e-3))
      score = area + 5.0 * red_touch
      if prefer_center is not None:
        score -= 4.0 * float(np.hypot(u - prefer_center[0], v - prefer_center[1]))
      if score > best_score:
        best_score = score
        best_mask = cnt_mask
    if best_mask is None:
      return None
    res = ray_plane_contour_pose(
        best_mask,
        k_mat,
        r_wc,
        t_wc,
        kitchen_scene.COUNTER_Z + item.half_height,
        min_area_px=80.0,
        prefer_center=prefer_center,
    )
    return DetectedObject(item.name, res[0], res[1], res[3], res[2]) if res else None

  def _detect_single_item(
      self,
      item: kitchen_scene.KitchenItemSpec,
      masks: dict[str, np.ndarray],
      k_mat: np.ndarray,
      r_wc: np.ndarray,
      t_wc: np.ndarray,
      prefer_center: tuple[float, float] | None = None,
  ) -> DetectedObject | None:
    """Segments a single named item from HSV masks and projects to 3D."""
    z_plane = kitchen_scene.COUNTER_Z + item.half_height
    kernel = np.ones((5, 5), np.uint8)

    if item.name in ('soda_can_red', 'condiment_ketchup'):
      return self._detect_red_item(
          item,
          masks['red'],
          masks['white'],
          k_mat,
          r_wc,
          t_wc,
          prefer_center=prefer_center,
      )

    if item.name == 'milk_carton':
      # Pure white carton + blue cap/stripe, excluding red-rimmed objects.
      red_dil = cv2.dilate(masks['red'], np.ones((11, 11), np.uint8))
      blue_dil = cv2.dilate(masks['blue'], np.ones((11, 11), np.uint8))
      w_clean = cv2.bitwise_and(masks['white'], cv2.bitwise_not(red_dil))
      w_closed = cv2.morphologyEx(w_clean, cv2.MORPH_CLOSE, kernel)
      w_cnts, _ = cv2.findContours(w_closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
      best_mask = None
      best_score = -1e9
      for cnt in w_cnts:
        area = float(cv2.contourArea(cnt))
        if area < 90.0:
          continue
        cnt_mask = np.zeros_like(masks['white'])
        cv2.drawContours(cnt_mask, [cnt], -1, 255, -1)
        blue_touch = float(np.count_nonzero(blue_dil & cnt_mask))
        if blue_touch < 15.0:
          continue
        m = cv2.moments(cnt)
        u = float(m['m10'] / max(m['m00'], 1e-3))
        v = float(m['m01'] / max(m['m00'], 1e-3))
        # Carton has both substantial white body and strong blue cap/stripe overlap.
        score = area + 6.0 * blue_touch
        if prefer_center is not None:
          score -= 4.0 * float(np.hypot(u - prefer_center[0], v - prefer_center[1]))
        if score > best_score:
          best_score = score
          best_mask = cnt_mask
      res = (
          ray_plane_contour_pose(
              best_mask, k_mat, r_wc, t_wc, z_plane, min_area_px=90.0, prefer_center=prefer_center
          )
          if best_mask is not None
          else None
      )
    elif item.name == 'soda_can_blue':
      # Either upright silver top bordered by blue rim, or tipped blue cylinder.
      blue_dil = cv2.dilate(masks['blue'], np.ones((9, 9), np.uint8))
      w_closed = cv2.morphologyEx(masks['white'], cv2.MORPH_CLOSE, kernel)
      w_cnts, _ = cv2.findContours(w_closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
      best_mask = None
      best_score = -1e9
      for cnt in w_cnts:
        area = float(cv2.contourArea(cnt))
        if area < 70.0:
          continue
        cnt_mask = np.zeros_like(masks['white'])
        cv2.drawContours(cnt_mask, [cnt], -1, 255, -1)
        blue_touch = float(np.count_nonzero(blue_dil & cnt_mask))
        if blue_touch < 5.0:
          continue
        m = cv2.moments(cnt)
        u = float(m['m10'] / max(m['m00'], 1e-3))
        v = float(m['m01'] / max(m['m00'], 1e-3))
        score = area + 5.0 * blue_touch
        if prefer_center is not None:
          score -= 4.0 * float(np.hypot(u - prefer_center[0], v - prefer_center[1]))
        if score > best_score:
          best_score = score
          best_mask = cnt_mask
      if best_mask is not None:
        res = ray_plane_contour_pose(
            best_mask, k_mat, r_wc, t_wc, z_plane, min_area_px=70.0, prefer_center=prefer_center
        )
      else:
        cand = cv2.morphologyEx(masks['blue'], cv2.MORPH_CLOSE, kernel)
        res = ray_plane_contour_pose(
            cand, k_mat, r_wc, t_wc, z_plane, min_area_px=25.0, prefer_center=prefer_center
        )
    elif item.name == 'dirty_cup':
      cand = cv2.morphologyEx(masks['cyan'], cv2.MORPH_CLOSE, kernel)
      res = ray_plane_contour_pose(
          cand, k_mat, r_wc, t_wc, z_plane, min_area_px=70.0, prefer_center=prefer_center
      )
    elif item.name == 'condiment_mustard':
      cand = cv2.morphologyEx(masks['yellow'], cv2.MORPH_CLOSE, kernel)
      res = ray_plane_contour_pose(
          cand, k_mat, r_wc, t_wc, z_plane, min_area_px=60.0, prefer_center=prefer_center
      )
    elif item.name == 'coffee_mug':
      # Mug has dark coffee center + terracotta body/handle; higher brightness/contrast vs soup stain.
      cand = cv2.morphologyEx(masks['terracotta'], cv2.MORPH_CLOSE, kernel)
      contours, _ = cv2.findContours(cand, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
      best_mask = None
      best_score = -1e9
      for cnt in contours:
        area = float(cv2.contourArea(cnt))
        if area < 80.0:
          continue
        m = cv2.moments(cnt)
        u = float(m['m10'] / max(m['m00'], 1e-3))
        v = float(m['m01'] / max(m['m00'], 1e-3))
        x, y, w, h = cv2.boundingRect(cnt)
        aspect = max(w, h) / max(1.0, min(w, h))
        # Coffee mug shows slight handle anisotropy or smaller orange fill than soup bowl.
        score = area + (200.0 if aspect > 1.12 else 0.0)
        if prefer_center is not None:
          score -= 4.0 * float(np.hypot(u - prefer_center[0], v - prefer_center[1]))
        if score > best_score:
          best_score = score
          best_mask = np.zeros_like(cand)
          cv2.drawContours(best_mask, [cnt], -1, 255, -1)
      res = (
          ray_plane_contour_pose(best_mask, k_mat, r_wc, t_wc, z_plane, min_area_px=80.0)
          if best_mask is not None
          else None
      )
    elif item.name == 'soup_bowl':
      cand = cv2.morphologyEx(masks['terracotta'], cv2.MORPH_CLOSE, kernel)
      contours, _ = cv2.findContours(cand, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
      best_mask = None
      best_score = -1e9
      for cnt in contours:
        area = float(cv2.contourArea(cnt))
        if area < 80.0:
          continue
        x, y, w, h = cv2.boundingRect(cnt)
        aspect = max(w, h) / max(1.0, min(w, h))
        m = cv2.moments(cnt)
        u = float(m['m10'] / max(m['m00'], 1e-3))
        v = float(m['m01'] / max(m['m00'], 1e-3))
        # Soup bowl is circular (aspect close to 1.0).
        score = area + (200.0 if aspect <= 1.15 else 0.0)
        if prefer_center is not None:
          score -= 4.0 * float(np.hypot(u - prefer_center[0], v - prefer_center[1]))
        if score > best_score:
          best_score = score
          best_mask = np.zeros_like(cand)
          cv2.drawContours(best_mask, [cnt], -1, 255, -1)
      res = (
          ray_plane_contour_pose(best_mask, k_mat, r_wc, t_wc, z_plane, min_area_px=80.0)
          if best_mask is not None
          else None
      )
    elif item.name in ('crumpled_trash', 'spice_jar'):
      cand = cv2.morphologyEx(masks['brown'], cv2.MORPH_CLOSE, kernel)
      min_a = 180.0 if item.name == 'crumpled_trash' else 140.0
      res = ray_plane_contour_pose(
          cand, k_mat, r_wc, t_wc, z_plane, min_area_px=min_a, prefer_center=prefer_center
      )
    else:
      return None

    if res is None:
      return None
    pos, yaw, area, bbox = res
    return DetectedObject(item.name, pos, yaw, bbox, area)

  def scan_overhead(
      self,
      data: mujoco.MjData,
      items: Sequence[kitchen_scene.KitchenItemSpec],
  ) -> tuple[dict[str, DetectedObject], DetectedObject | None, np.ndarray]:
    """Captures top_down RGB and localizes all visible messy items & sponge."""
    rgb = self._render_rgb(data, 'top_down')
    k_mat, r_wc, t_wc = camera_intrinsics_and_extrinsics(
        self.model, data, 'top_down', self.top_w, self.top_h
    )
    active_roi, sponge_roi, _ = self._roi_masks(data)
    raw_masks = self._hsv_masks(rgb)

    active_masks = {k: cv2.bitwise_and(m, active_roi) for k, m in raw_masks.items()}
    detections: dict[str, DetectedObject] = {}

    # Claim detected bounding boxes per shared color family so two items
    # (e.g. mug vs bowl, milk_carton vs soda_can_blue) never alias onto one blob.
    # Claim detected bounding boxes per shared color family cleanly:
    # ketchup -> red can, terracotta dishes before white/blue items, carton -> blue can.
    priority = {
        'condiment_ketchup': 0,
        'soda_can_red': 1,
        'coffee_mug': 2,
        'soup_bowl': 3,
        'milk_carton': 4,
        'soda_can_blue': 5,
    }
    ordered_items = sorted(items, key=lambda it: priority.get(it.name, 10))
    claimed = np.zeros((self.top_h, self.top_w), dtype=np.uint8)
    for item in ordered_items:
      masked = {
          k: cv2.bitwise_and(m, cv2.bitwise_not(claimed))
          for k, m in active_masks.items()
      }
      det = self._detect_single_item(item, masked, k_mat, r_wc, t_wc)
      if det is not None:
        detections[item.name] = det
        x, y, w, h = det.bbox
        cv2.rectangle(
            claimed,
            (max(0, x - 4), max(0, y - 4)),
            (min(self.top_w, x + w + 4), min(self.top_h, y + h + 4)),
            255,
            -1,
        )

    # Detect kitchen_sponge on its resting ledge.
    sp_mask = cv2.bitwise_and(raw_masks['green'], sponge_roi)
    sp_mask = cv2.morphologyEx(sp_mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    sp_res = ray_plane_contour_pose(
        sp_mask,
        k_mat,
        r_wc,
        t_wc,
        kitchen_scene.COUNTER_Z + kitchen_scene.SPONGE_HALF_SIZE[2],
        min_area_px=120.0,
    )
    sponge_det = (
        DetectedObject('kitchen_sponge', sp_res[0], sp_res[1], sp_res[3], sp_res[2])
        if sp_res is not None
        else None
    )
    return detections, sponge_det, rgb

  def refine_with_wrist(
      self,
      data: mujoco.MjData,
      item: kitchen_scene.KitchenItemSpec,
  ) -> tuple[DetectedObject | None, np.ndarray]:
    """Refines target (x, y, yaw) from panda_wrist_camera RGB during PRE_GRASP hover."""
    rgb = self._render_rgb(data, 'panda_wrist_camera')
    k_mat, r_wc, t_wc = camera_intrinsics_and_extrinsics(
        self.model, data, 'panda_wrist_camera', self.wrist_w, self.wrist_h
    )
    # Mask out outer 18 px edge so fingertip brackets never confuse segmentation.
    center_roi = np.zeros((self.wrist_h, self.wrist_w), dtype=np.uint8)
    center_roi[18 : self.wrist_h - 18, 18 : self.wrist_w - 18] = 255
    masks = {
        k: cv2.bitwise_and(m, center_roi)
        for k, m in self._hsv_masks(rgb).items()
    }
    prefer = (0.5 * self.wrist_w, 0.5 * self.wrist_h)
    det = self._detect_single_item(
        item, masks, k_mat, r_wc, t_wc, prefer_center=prefer
    )
    return det, rgb

  def detect_crumbs_overhead(self, data: mujoco.MjData) -> list[np.ndarray]:
    """Detects remaining brown crumbs in the spill zone from top_down RGB."""
    rgb = self._render_rgb(data, 'top_down')
    k_mat, r_wc, t_wc = camera_intrinsics_and_extrinsics(
        self.model, data, 'top_down', self.top_w, self.top_h
    )
    _, _, crumb_roi = self._roi_masks(data)
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    h, s, v = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]

    # Mask out sponge (green/yellow) and dark/white robot arm occlusion.
    arm_or_sponge = (
        ((s <= 25) & (v <= 95))  # dark grey robot joints
        | ((h >= 45) & (h <= 85) & (s >= 80))  # green sponge top
        | ((h >= 22) & (h <= 36) & (s >= 150) & (v >= 170))  # yellow sponge foam
    ).astype(np.uint8) * 255
    arm_or_sponge = cv2.dilate(arm_or_sponge, np.ones((11, 11), np.uint8))

    crumb_mask = (
        (h >= 10) & (h <= 25) & (s >= 90) & (v >= 60) & (v <= 240)
    ).astype(np.uint8) * 255
    crumb_mask = cv2.bitwise_and(crumb_mask, crumb_roi)
    crumb_mask = cv2.bitwise_and(crumb_mask, cv2.bitwise_not(arm_or_sponge))

    contours, _ = cv2.findContours(
        crumb_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    crumbs_3d: list[np.ndarray] = []
    z_crumb = kitchen_scene.COUNTER_Z + 0.0085
    for cnt in contours:
      area = float(cv2.contourArea(cnt))
      if 7.0 <= area <= 220.0:
        m = cv2.moments(cnt)
        if m['m00'] > 1e-3:
          u = float(m['m10'] / m['m00'])
          v_px = float(m['m01'] / m['m00'])
          p3 = project_pixel_to_plane(u, v_px, k_mat, r_wc, t_wc, z_crumb)
          crumbs_3d.append(p3)
    return crumbs_3d

  @staticmethod
  def render_debug_overlay(
      rgb: np.ndarray,
      detections: dict[str, DetectedObject],
      sponge_det: DetectedObject | None,
      crumbs: Sequence[np.ndarray],
      k_mat: np.ndarray,
      r_wc: np.ndarray,
      t_wc: np.ndarray,
  ) -> np.ndarray:
    """Draws detected item boxes, labels, and projected crumbs onto an RGB frame."""
    vis = rgb.copy()
    for name, det in detections.items():
      x, y, w, h = det.bbox
      cv2.rectangle(vis, (x, y), (x + w, y + h), (30, 210, 90), 2)
      label = f'{name} ({det.pos[0]:.2f},{det.pos[1]:.2f})'
      cv2.putText(
          vis,
          label,
          (max(2, x - 12), max(14, y - 5)),
          cv2.FONT_HERSHEY_SIMPLEX,
          0.36,
          (15, 30, 15),
          2,
      )
      cv2.putText(
          vis,
          label,
          (max(2, x - 12), max(14, y - 5)),
          cv2.FONT_HERSHEY_SIMPLEX,
          0.36,
          (50, 240, 110),
          1,
      )

    if sponge_det is not None:
      x, y, w, h = sponge_det.bbox
      cv2.rectangle(vis, (x, y), (x + w, y + h), (255, 190, 20), 2)
      cv2.putText(
          vis,
          'sponge',
          (x, max(14, y - 5)),
          cv2.FONT_HERSHEY_SIMPLEX,
          0.38,
          (255, 190, 20),
          1,
      )

    for cp in crumbs:
      p_cam = r_wc.T @ (cp - t_wc)
      if p_cam[2] > 0.1:
        uv = k_mat @ (p_cam / p_cam[2])
        cv2.circle(
            vis, (int(round(uv[0])), int(round(uv[1]))), 6, (255, 70, 30), 2
        )
    return vis
