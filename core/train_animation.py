"""
Training Animation Widget
Muestra una animación en tiempo real junto al monitor GPU CUDA únicamente
durante el entrenamiento:
- Izquierda: Planeta Tierra girando.
- Centro: Icono de texto flotando desde el interior del planeta hacia el cerebro.
- Derecha: Cerebro que se va rellenando de forma animada y se completa cada 3 iconos.
"""

import math
import tkinter as tk
import customtkinter as ctk


class TrainingAnimationWidget(ctk.CTkFrame):
    """Widget animado que indica visualmente que el entrenamiento avanza correctamente."""

    BG_COLOR = "#2b2b2b"

    def __init__(self, master, **kwargs):
        bg_color = self.BG_COLOR
        try:
            fg = master.cget("fg_color")
            resolved = master._apply_appearance_mode(fg)
            if isinstance(resolved, str) and resolved.startswith("#"):
                bg_color = resolved
        except Exception:
            pass

        super().__init__(
            master,
            fg_color="transparent",
            corner_radius=0,
            border_width=0,
            height=64,
            **kwargs,
        )
        self.pack_propagate(False)

        self.canvas = tk.Canvas(
            self,
            bg=bg_color,
            highlightthickness=0,
            bd=0,
            height=58,
        )
        self.canvas.pack(fill="both", expand=True, padx=6, pady=3)

        self._running = False
        self._after_id = None

        # Estado de la animación
        self._earth_angle = 0.0
        self._icon_progress = 0.0  # 0.0 (en planeta) -> 1.0 (en cerebro)
        self._wave_phase = 0.0
        self._fill_stage = 0       # 0, 1, 2, 3 (3 = completo)
        self._fill_level = 0.0     # Valor interpolado 0.0 .. 1.0
        self._pulse_timer = 0.0    # Efecto brillo al completar los 3 iconos

    def start(self):
        """Muestra el widget y arranca la animación."""
        if self._running:
            return
        self._running = True
        self._icon_progress = 0.0
        self._fill_stage = 0
        self._fill_level = 0.0
        self._pulse_timer = 0.0
        self.grid()
        self._tick()

    def stop(self):
        """Detiene la animación y oculta el widget."""
        self._running = False
        if self._after_id is not None:
            try:
                self.after_cancel(self._after_id)
            except Exception:
                pass
            self._after_id = None
        self.canvas.delete("all")
        self.grid_remove()

    def _tick(self):
        if not self._running:
            return

        # Avanzar rotación del planeta (~30 fps)
        self._earth_angle = (self._earth_angle + 0.065) % (2.0 * math.pi)
        self._wave_phase = (self._wave_phase + 0.14) % (2.0 * math.pi)

        # Si está en pausa de celebración tras completar 3/3
        if self._pulse_timer > 0.0:
            self._pulse_timer -= 0.033
            if self._pulse_timer <= 0.0:
                self._pulse_timer = 0.0
                self._fill_stage = 0
                self._fill_level = 0.0
                self._icon_progress = 0.0
        else:
            # Avanzar icono de texto desde el planeta hasta el cerebro (~2.1s por viaje)
            self._icon_progress += 0.016
            if self._icon_progress >= 1.0:
                self._icon_progress = 0.0
                self._fill_stage += 1
                if self._fill_stage >= 3:
                    self._fill_stage = 3
                    self._pulse_timer = 0.55

            target_fill = self._fill_stage / 3.0
            self._fill_level += (target_fill - self._fill_level) * 0.18

        self._draw_scene()
        self._after_id = self.after(33, self._tick)

    def _draw_scene(self):
        c = self.canvas
        c.delete("all")

        w = max(c.winfo_width(), 180)
        h = max(c.winfo_height(), 54)
        cy = h / 2.0

        planet_cx = 32.0
        planet_r = min(20.0, h * 0.36)
        brain_cx = w - 34.0
        brain_r = min(20.0, h * 0.36)

        # 1. Camino neural sutil entre planeta y cerebro
        c.create_line(
            planet_cx + planet_r + 6,
            cy,
            brain_cx - brain_r - 6,
            cy,
            fill="#1e293b",
            dash=(4, 5),
            width=1,
        )

        # 2. Planeta Tierra girando (izquierda)
        self._draw_earth(c, planet_cx, cy, planet_r)

        # 3. Cabeza de perfil rellenándose (derecha)
        self._draw_head(c, brain_cx, cy, brain_r)

        # 4. Icono de texto flotando (sale del interior del planeta y entra en la cabeza)
        if self._pulse_timer <= 0.0:
            self._draw_flying_text_icon(c, planet_cx, brain_cx, cy)

        # Redibujar borde frontal sutil del planeta y cabeza cuando el icono está justo saliendo o entrando
        if self._icon_progress < 0.14:
            self._draw_earth_rim(c, planet_cx, cy, planet_r)
        elif self._icon_progress > 0.86:
            self._draw_head_outline(c, brain_cx, cy, brain_r)

    def _draw_earth(self, c: tk.Canvas, cx: float, cy: float, r: float):
        # Halo atmosférico
        c.create_oval(
            cx - r - 3, cy - r - 3, cx + r + 3, cy + r + 3,
            outline="#1d4ed8", width=1
        )
        # Océano
        c.create_oval(
            cx - r, cy - r, cx + r, cy + r,
            fill="#0284c7", outline="#38bdf8", width=1.5
        )
        # Brillo oceánico
        c.create_oval(
            cx - r * 0.65, cy - r * 0.72, cx + r * 0.15, cy - r * 0.05,
            fill="#0ea5e9", outline=""
        )

        # Continentes simplificados en proyección esférica rotando de izquierda a derecha
        continents = [
            # (lon_deg, lat_deg, rx_deg, ry_deg, color)
            (0, 22, 26, 18, "#22c55e"),     # América Norte
            (25, -22, 18, 22, "#16a34a"),   # América Sur
            (115, 32, 24, 14, "#22c55e"),   # Europa
            (130, -8, 22, 24, "#15803d"),   # África
            (215, 25, 34, 20, "#22c55e"),   # Asia
            (250, -28, 16, 12, "#16a34a"),  # Oceanía
        ]
        for lon_deg, lat_deg, rx_deg, ry_deg, color in continents:
            lon = math.radians(lon_deg) + self._earth_angle
            # Solo visible en el hemisferio frontal (cos(lon) > -0.25)
            depth = math.cos(lon)
            if depth <= -0.15:
                continue

            lat = math.radians(lat_deg)
            px = cx + r * 0.82 * math.sin(lon) * math.cos(lat)
            py = cy - r * 0.82 * math.sin(lat)

            # Achatamiento horizontal en los bordes de la esfera
            vis_scale = max(0.15, depth)
            w_blob = r * (rx_deg / 90.0) * vis_scale * 1.15
            h_blob = r * (ry_deg / 90.0) * 1.05

            # Asegurar que el continente no sobresalga del disco del planeta
            dx = px - cx
            dy = py - cy
            max_dist = math.hypot(dx, dy) + max(w_blob, h_blob) * 0.5
            if max_dist > r - 1:
                shrink = max(0.25, (r - 1.5 - math.hypot(dx, dy)) / max(w_blob, h_blob, 1.0))
                w_blob *= shrink
                h_blob *= shrink

            if w_blob >= 1.5 and h_blob >= 1.5:
                c.create_oval(
                    px - w_blob, py - h_blob, px + w_blob, py + h_blob,
                    fill=color, outline=""
                )

        # Sombra sutil en el borde derecho
        c.create_arc(
            cx - r, cy - r, cx + r, cy + r,
            start=-65, extent=130, style=tk.ARC, outline="#0369a1", width=2
        )

    def _draw_earth_rim(self, c: tk.Canvas, cx: float, cy: float, r: float):
        c.create_oval(
            cx - r, cy - r, cx + r, cy + r,
            outline="#38bdf8", width=1.5
        )

    def _head_polygon_points(self, cx: float, cy: float, r: float):
        """
        Devuelve los puntos del perfil lateral de una cabeza humana mirando hacia la izquierda.
        """
        raw = [
            (0.05, -0.94),
            (-0.24, -0.90),
            (-0.46, -0.76),
            (-0.58, -0.52),
            (-0.60, -0.32),   # Entrecejo
            (-0.58, -0.20),   # Puente nariz
            (-0.84, 0.04),    # Punta de la nariz
            (-0.62, 0.10),    # Base nariz
            (-0.66, 0.22),    # Labio superior
            (-0.56, 0.28),    # Boca
            (-0.64, 0.36),    # Labio inferior
            (-0.56, 0.56),    # Barbilla
            (-0.30, 0.62),    # Mandíbula
            (-0.22, 0.92),    # Cuello delante
            (0.34, 0.92),     # Cuello detrás
            (0.36, 0.56),     # Nuca
            (0.62, 0.32),     # Parte trasera baja
            (0.76, -0.05),    # Parte trasera media
            (0.74, -0.44),    # Parte trasera alta
            (0.56, -0.74),    # Coronilla trasera
            (0.32, -0.90),    # Coronilla
        ]
        pts = []
        for ox, oy in raw:
            pts.extend([cx + ox * r, cy + oy * r])
        return pts

    @staticmethod
    def _clip_poly_below_y(pts, y_limit: float):
        """Recorta un polígono quedándose solo con la parte con y >= y_limit."""
        clipped = []
        num_pts = len(pts) // 2
        for i in range(num_pts):
            x1, y1 = pts[2 * i], pts[2 * i + 1]
            x2, y2 = pts[2 * ((i + 1) % num_pts)], pts[2 * ((i + 1) % num_pts) + 1]
            inside1 = y1 >= y_limit
            inside2 = y2 >= y_limit
            if inside1:
                clipped.extend([x1, y1])
            if inside1 != inside2 and abs(y2 - y1) > 1e-5:
                t = (y_limit - y1) / (y2 - y1)
                clipped.extend([x1 + t * (x2 - x1), y_limit])
        return clipped

    def _draw_head(self, c: tk.Canvas, cx: float, cy: float, r: float):
        pts = self._head_polygon_points(cx, cy, r)

        # Brillo si acaba de llenarse (3/3)
        if self._pulse_timer > 0.0:
            glow_r = r + 4 + 2 * math.sin(self._pulse_timer * 20.0)
            c.create_oval(
                cx - glow_r, cy - glow_r, cx + glow_r, cy + glow_r,
                outline="#34d399", width=2
            )

        # Fondo oscuro de la silueta
        c.create_polygon(pts, fill="#1e293b", outline="")

        # Relleno progresivo de abajo hacia arriba según self._fill_level (0..1)
        if self._fill_level > 0.01:
            fill_color = "#10b981" if self._fill_stage >= 3 else "#06b6d4"
            highlight_color = "#6ee7b7" if self._fill_stage >= 3 else "#67e8f9"

            y_bottom = cy + r * 0.92
            y_top = cy - r * 0.94
            fill_y_limit = y_bottom - (y_bottom - y_top) * min(1.0, self._fill_level)

            clipped = self._clip_poly_below_y(pts, fill_y_limit)
            if len(clipped) >= 6:
                c.create_polygon(clipped, fill=fill_color, outline="")

            c.create_line(
                cx - r * 0.75, fill_y_limit, cx + r * 0.72, fill_y_limit,
                fill=highlight_color, width=1.5
            )

        # Contorno y detalles sutiles de la cabeza
        self._draw_head_outline(c, cx, cy, r)

    def _draw_head_outline(self, c: tk.Canvas, cx: float, cy: float, r: float):
        pts = self._head_polygon_points(cx, cy, r)
        outline_col = "#34d399" if self._pulse_timer > 0.0 else "#38bdf8"
        c.create_polygon(pts, fill="", outline=outline_col, width=1.7, joinstyle=tk.ROUND)

        # Detalle sutil de oreja y ojo para reforzar el perfil humano
        detail_col = "#e2e8f0" if self._fill_level > 0.45 else "#64748b"
        # Ojo (perfil)
        c.create_line(
            cx - r * 0.48, cy - r * 0.24,
            cx - r * 0.34, cy - r * 0.24,
            fill=detail_col, width=1.4
        )
        # Oreja curva
        c.create_arc(
            cx + r * 0.06, cy - r * 0.08,
            cx + r * 0.26, cy + r * 0.24,
            start=-80, extent=190, style=tk.ARC, outline=detail_col, width=1.3
        )

    def _draw_flying_text_icon(self, c: tk.Canvas, start_x: float, end_x: float, cy: float):
        p = self._icon_progress
        x = start_x + (end_x - start_x) * p
        # Movimiento suave flotante en forma de onda
        float_y = math.sin(self._wave_phase) * 5.5 + math.sin(p * math.pi) * -3.0
        y = cy + float_y

        # Escala al salir del interior del planeta y al entrar en el cerebro
        scale = 1.0
        if p < 0.15:
            scale = 0.45 + (p / 0.15) * 0.55
        elif p > 0.85:
            scale = 0.45 + ((1.0 - p) / 0.15) * 0.55

        w_card = 9.0 * scale
        h_card = 11.0 * scale

        # Estela de partículas suaves detrás del icono
        if 0.12 < p < 0.90:
            for idx, offset in enumerate((12, 22)):
                tx = x - offset
                ty = cy + math.sin(self._wave_phase - idx * 0.6) * 4.5
                pr = 2.2 - idx * 0.7
                c.create_oval(
                    tx - pr, ty - pr, tx + pr, ty + pr,
                    fill="#38bdf8" if idx == 0 else "#0284c7", outline=""
                )

        # Tarjeta/documento con texto
        c.create_rectangle(
            x - w_card, y - h_card, x + w_card, y + h_card,
            fill="#f8fafc", outline="#38bdf8", width=1.3
        )
        # Cabecera de color del icono
        c.create_rectangle(
            x - w_card, y - h_card, x + w_card, y - h_card * 0.48,
            fill="#38bdf8", outline=""
        )
        # Tres líneas simulando texto
        if scale > 0.55:
            for row, line_w in enumerate((0.65, 0.50, 0.60)):
                ly = y - h_card * 0.10 + row * (4.2 * scale)
                c.create_line(
                    x - w_card * 0.65, ly,
                    x - w_card * 0.65 + (w_card * 1.3 * line_w), ly,
                    fill="#0f172a", width=1.2
                )
