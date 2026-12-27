"""Minimalist translucent smoked-obsidian glass HUD with 2x supersampled weather icons.

Starts collapsed as an unobtrusive bottom-left corner pill (`Taiga · Low sun  Tab`),
expands cleanly on Tab / Ctrl / click, and fades almost completely away in Dark Mode.
"""
from __future__ import annotations
from dataclasses import dataclass
import math
import pygame
from biomes import BIOME_LABELS

# High-contrast opaque reference palette (WCAG AA >= 4.5:1 verified on GROUND & SELECTED)
INK = (242, 245, 247)
MUTED = (176, 185, 192)
GROUND = (12, 15, 18)
SURFACE = (24, 30, 35)
SELECTED = (34, 41, 47)
DIVIDER = (46, 56, 64)
ACCENT = (182, 214, 232)

# Translucent RGBA glass fills composited cleanly via SRC_OVER onto smoked-obsidian panel
GLASS_BG = (11, 14, 17, 214)
GLASS_BORDER = (214, 228, 238, 48)
GLASS_SHEEN = (232, 242, 250, 26)
GLASS_SEL = (188, 214, 232, 34)
GLASS_HOVER = (188, 214, 232, 18)
GLASS_DIVIDER = (210, 224, 234, 28)
ACCENT_RGBA = (186, 218, 236, 238)
SECTION_INK = (138, 152, 164)

BIOME_SHORT = ('Taiga', 'Frozen Lake', 'Alpine Ridge', 'Outpost')

PANEL_W = 292
PANEL_H = 446
PILL_W = 266
PILL_H = 38

_ICON_CACHE: dict[tuple[int, tuple[int, ...]], pygame.Surface] = {}


def control_rect(size, collapsed: bool = False):
    x = 16 if size[0] < 800 else 24
    margin_b = 16 if size[1] < 540 else 24
    if collapsed:
        return pygame.Rect(x, max(8, size[1] - PILL_H - margin_b), PILL_W, PILL_H)
    return pygame.Rect(x, max(8, size[1] - PANEL_H - margin_b), PANEL_W, PANEL_H)


def _make_icon_surface(state: int, color: tuple[int, ...]) -> pygame.Surface:
    """Render a crisp 2x-supersampled anti-aliased weather glyph (56x56 -> 28x28)."""
    key = (int(state), tuple(color))
    cached = _ICON_CACHE.get(key)
    if cached is not None:
        return cached
    hi = pygame.Surface((56, 56), pygame.SRCALPHA)
    col = (*color[:3], 245) if len(color) == 3 else color
    dim = (*color[:3], 150)
    cx, cy = 28, 28
    if state == 0:  # Low sun + crisp rays above horizon
        pygame.draw.line(hi, dim, (8, cy + 7), (48, cy + 7), 2)
        pygame.draw.arc(hi, col, (cx - 13, cy - 8, 26, 26), 0.04, math.pi - 0.04, 2)
        for ang_deg in (90, 48, 132):
            a = math.radians(ang_deg)
            x0, y0 = cx + math.cos(a) * 16.5, cy + 4 - math.sin(a) * 16.5
            x1, y1 = cx + math.cos(a) * 22.0, cy + 4 - math.sin(a) * 22.0
            pygame.draw.line(hi, col, (round(x0), round(y0)), (round(x1), round(y1)), 2)
    elif state == 1:  # Blue hour horizon + Belt of Venus arch + evening star
        pygame.draw.line(hi, dim, (8, cy + 9), (48, cy + 9), 2)
        pygame.draw.arc(hi, col, (cx - 17, cy - 9, 34, 32), 0.14, math.pi - 0.14, 2)
        pygame.draw.arc(hi, dim, (cx - 11, cy - 3, 22, 22), 0.18, math.pi - 0.18, 2)
        # Tiny 4-point evening star
        sx, sy = cx + 12, cy - 14
        pygame.draw.line(hi, col, (sx - 4, sy), (sx + 4, sy), 2)
        pygame.draw.line(hi, col, (sx, sy - 4), (sx, sy + 4), 2)
    elif state == 2:  # Quiet snowfall (delicate 6-spoke crystal + soft drifting flakes)
        for k in range(3):
            a = math.radians(k * 60.0 + 30.0)
            dx, dy = math.cos(a) * 13.0, math.sin(a) * 13.0
            pygame.draw.line(hi, col, (round(cx - dx), round(cy - dy)), (round(cx + dx), round(cy + dy)), 2)
        pygame.draw.circle(hi, col, (cx, cy), 3)
        for fx, fy in ((-15, -11), (15, -9), (-14, 13), (14, 12)):
            pygame.draw.circle(hi, dim, (cx + fx, cy + fy), 2)
    elif state == 3:  # Whiteout blizzard (sweeping wind streaks + driven snow)
        for dy, x0, x1 in ((-10, 9, 38), (0, 7, 44), (10, 12, 39)):
            pygame.draw.line(hi, col if dy == 0 else dim, (x0, cy + dy), (x1, cy + dy - 3), 2)
        pygame.draw.circle(hi, col, (44, cy - 11), 3)
        pygame.draw.circle(hi, col, (46, cy + 7), 3)
        pygame.draw.circle(hi, dim, (11, cy + 12), 2)
    elif state == 4:  # Cold rain (clean cloud contour + oblique raindrop streaks)
        pygame.draw.arc(hi, col, (cx - 16, cy - 18, 32, 24), 0.05, math.pi - 0.05, 2)
        pygame.draw.line(hi, col, (cx - 17, cy - 5), (cx + 17, cy - 5), 2)
        for dx, y0, y1 in ((-10, 2, 16), (0, 4, 19), (10, 2, 16)):
            pygame.draw.line(hi, col, (cx + dx, cy + y0), (cx + dx - 5, cy + y1), 2)
    else:  # Polar night (clean crescent moon + delicate stars)
        pygame.draw.circle(hi, col, (cx - 2, cy), 14, 2)
        # Mask inner circle cleanly on a temporary surface to form crisp hollow crescent
        cres = pygame.Surface((56, 56), pygame.SRCALPHA)
        pygame.draw.circle(cres, col, (cx - 2, cy), 13)
        pygame.draw.circle(cres, (0, 0, 0, 0), (cx + 5, cy - 4), 12)
        hi.fill((0, 0, 0, 0))
        hi.blit(cres, (0, 0))
        for sx, sy, sr in ((cx + 13, cy - 12, 2), (cx + 16, cy + 2, 2), (cx + 8, cy + 13, 2)):
            pygame.draw.circle(hi, col, (sx, sy), sr)
    surf = pygame.transform.smoothscale(hi, (28, 28))
    _ICON_CACHE[key] = surf
    return surf


def weather_icon(s, state, center, color=INK):
    """Blit crisp 2x-supersampled weather icon centered at `center`."""
    glyph = _make_icon_surface(state, color)
    s.blit(glyph, (int(center[0]) - 14, int(center[1]) - 14))


def _render_spaced(font: pygame.font.Font, text: str, color, tracking: int = 2) -> pygame.Surface:
    """Render clean uppercase micro-header text with subtle editorial letter-spacing."""
    glyphs = [font.render(ch, True, color) for ch in text]
    w = sum(g.get_width() for g in glyphs) + tracking * max(0, len(glyphs) - 1)
    h = max((g.get_height() for g in glyphs), default=1)
    out = pygame.Surface((max(1, w), max(1, h)), pygame.SRCALPHA)
    x = 0
    for g in glyphs:
        out.blit(g, (x, 0))
        x += g.get_width() + tracking
    return out


@dataclass
class Item:
    key: str
    rect: pygame.Rect
    kind: str
    label: str = ''
    value: object = None
    note: str = ''


class FieldUI:
    def __init__(self, root):
        p = str(root / 'assets' / 'fonts' / 'InstrumentSans.ttf')
        self.font = pygame.font.Font(p, 15)
        self.small = pygame.font.Font(p, 12)
        self.micro = pygame.font.Font(p, 10)
        self.biome_font = pygame.font.Font(p, 13)
        self.open = False
        # Start collapsed to sleek minimal bottom-left corner pill for clean viewport immersion!
        self.collapsed = True
        self.page = 0
        self.focus = 0
        self.scroll = 0
        self.max_scroll = 0
        self.drag = None
        self.keyboard = False
        self.panel = pygame.Rect(0, 0, PILL_W, PILL_H)
        self.content = self.panel.copy()
        self.items = []
        self.revision = 0

    @property
    def _is_collapsed(self) -> bool:
        return bool(self.collapsed and not self.open)

    def toggle_open(self):
        """Tab / Esc: toggle cleanly between expanded interactive panel and sleek collapsed corner pill."""
        if self.open:
            self.open = False
            self.collapsed = True
        else:
            self.collapsed = False
            self.open = True
            self.focus = 0
        self.revision += 1

    def toggle_minimize(self):
        """Ctrl: toggle cleanly between compact corner pill and expanded HUD panel."""
        if self.collapsed:
            self.collapsed = False
        else:
            self.collapsed = True
            self.open = False
        self.revision += 1

    def toggle(self, page=None):
        self.toggle_open()

    def layout(self, size, cycle, prefs, audio, biome_id=0):
        collapsed = self._is_collapsed
        self.panel = control_rect(size, collapsed=collapsed)
        if collapsed:
            self.content = pygame.Rect(0, 0, PILL_W, PILL_H)
            self.items = [Item('pill', pygame.Rect(0, 0, PILL_W, PILL_H), 'expand', 'Expand')]
            return
        self.content = pygame.Rect(10, 10, PANEL_W - 20, PANEL_H - 20)
        items = []
        bw = (PANEL_W - 26) // 2
        for i, short_name in enumerate(BIOME_SHORT):
            col = i % 2
            row = i // 2
            rx = 10 + col * (bw + 6)
            ry = 25 + row * 30
            items.append(Item(f'biome{i}', pygame.Rect(rx, ry, bw, 26), 'biome', short_name, i, BIOME_LABELS[i]))
        notes = getattr(cycle, 'descriptions', ('',) * len(cycle.labels))
        row_h = 41
        for i, label in enumerate(cycle.labels):
            ry = 109 + i * (row_h + 2)
            note = notes[i] if i < len(notes) else ''
            items.append(Item(f'state{i}', pygame.Rect(10, ry, PANEL_W - 20, row_h), 'weather', label, i, note))
        monsters_on = bool(prefs.get('monsters', False)) if isinstance(prefs, dict) else False
        items.append(Item(
            'monsters',
            pygame.Rect(10, 378, PANEL_W - 20, 34),
            'toggle',
            'Monsters',
            monsters_on,
            'Roaming entities',
        ))
        self.items = items

    def focusable(self):
        return self.items

    def hovered_index(self, size):
        if not self.open and not self._is_collapsed:
            return -1
        panel = control_rect(size, collapsed=self._is_collapsed)
        mx, my = pygame.mouse.get_pos()
        point = (mx - panel.x, my - panel.y)
        for i, item in enumerate(self.items):
            if item.rect.collidepoint(point):
                return i
        return -1

    def handle(self, event, size, cycle, prefs, audio, biome_id=0):
        self.layout(size, cycle, prefs, audio, biome_id)
        if self._is_collapsed:
            if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                if self.panel.collidepoint(event.pos):
                    return ('expand', None)
                return ('resume', None)
            return None
        n = len(self.items)
        if event.type == pygame.KEYDOWN:
            self.keyboard = True
            if event.key in (pygame.K_UP, pygame.K_DOWN):
                back = event.key == pygame.K_UP
                self.focus = (self.focus + (-1 if back else 1)) % n
                return None
            if event.key in (pygame.K_RETURN, pygame.K_SPACE):
                it = self.items[self.focus]
                if it.kind == 'biome':
                    return ('biome', it.value)
                if it.kind == 'toggle':
                    return ('setting', (it.key, not bool(it.value)))
                return ('state', it.value)
            if event.key in (pygame.K_LEFT, pygame.K_RIGHT):
                step = -1 if event.key == pygame.K_LEFT else 1
                it = self.items[self.focus]
                if it.kind == 'biome':
                    return ('biome', (biome_id + step) % len(BIOME_LABELS))
                if it.kind == 'toggle':
                    return ('setting', (it.key, not bool(it.value)))
                return ('state', (cycle.index + step) % len(cycle.labels))
        if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
            self.keyboard = False
            point = (event.pos[0] - self.panel.x, event.pos[1] - self.panel.y)
            for item in self.items:
                if item.rect.collidepoint(point):
                    if item.kind == 'biome':
                        return ('biome', item.value)
                    if item.kind == 'toggle':
                        return ('setting', (item.key, not bool(item.value)))
                    return ('state', item.value)
            return ('resume', None)
        return None

    def _blit_rect(self, dst: pygame.Surface, color, rect, radius: int = 0, width: int = 0):
        """Alpha-blend a rounded rectangle onto `dst` using Porter-Duff SRC_OVER (never overwrites glass alpha!)."""
        r = pygame.Rect(rect)
        if r.width <= 0 or r.height <= 0:
            return
        tmp = pygame.Surface(r.size, pygame.SRCALPHA)
        pygame.draw.rect(tmp, color, (0, 0, r.width, r.height), width=width, border_radius=radius)
        dst.blit(tmp, r.topleft)

    def _blit_hline(self, dst: pygame.Surface, color, x0: int, x1: int, y: int):
        w = max(0, x1 - x0)
        if w <= 0:
            return
        tmp = pygame.Surface((w, 1), pygame.SRCALPHA)
        tmp.fill(color)
        dst.blit(tmp, (x0, y))

    def _draw_glass_frame(self, s: pygame.Surface, radius: int):
        w, h = s.get_size()
        pygame.draw.rect(s, GLASS_BG, (0, 0, w, h), border_radius=radius)
        # Delicate 1 px top frosted highlight sheen & perimeter hairline (SRC_OVER blended!)
        self._blit_hline(s, GLASS_SHEEN, radius, w - radius, 1)
        self._blit_rect(s, GLASS_BORDER, (0, 0, w, h), radius=radius, width=1)

    def draw(self, size, cycle, prefs, audio, notice='', biome_id=0):
        self.layout(size, cycle, prefs, audio, biome_id)
        s = pygame.Surface(self.panel.size, pygame.SRCALPHA)
        point = pygame.mouse.get_pos()
        point = (point[0] - self.panel.x, point[1] - self.panel.y)

        if self._is_collapsed:
            self._draw_glass_frame(s, radius=10)
            hover = pygame.Rect(0, 0, PILL_W, PILL_H).collidepoint(point) and self.open
            if hover:
                self._blit_rect(s, GLASS_HOVER, (2, 2, PILL_W - 4, PILL_H - 4), radius=8)
            # Subtle vertical ice-frost hairline accent on left edge
            self._blit_rect(s, ACCENT_RGBA, (7, 10, 2, PILL_H - 20), radius=1)
            weather_icon(s, cycle.index, (26, PILL_H // 2), color=INK)
            label_text = notice if notice else f'{BIOME_SHORT[biome_id]}  ·  {cycle.labels[cycle.index]}'
            txt = self.small.render(label_text, True, INK)
            s.blit(txt, (45, (PILL_H - txt.get_height()) // 2))
            hint = self.micro.render('TAB', True, SECTION_INK)
            s.blit(hint, (PILL_W - hint.get_width() - 12, (PILL_H - hint.get_height()) // 2 + 1))
            if cycle.progress < 1.0:
                bar_w = max(4, round(cycle.progress * (PILL_W - 20)))
                self._blit_rect(s, ACCENT_RGBA, (10, PILL_H - 3, bar_w, 2), radius=1)
            return s, self.panel

        self._draw_glass_frame(s, radius=12)
        # Clean spaced uppercase micro-headers
        reg_hdr = _render_spaced(self.micro, 'REGION', SECTION_INK, tracking=2)
        s.blit(reg_hdr, (12, 10))
        self._blit_hline(s, GLASS_DIVIDER, 10, PANEL_W - 10, 88)
        atm_hdr = _render_spaced(self.micro, 'ATMOSPHERE', SECTION_INK, tracking=2)
        s.blit(atm_hdr, (12, 94))
        self._blit_hline(s, GLASS_DIVIDER, 10, PANEL_W - 10, 372)

        for idx, item in enumerate(self.items):
            rect = item.rect
            hover = self.open and rect.collidepoint(point)
            if item.kind == 'biome':
                selected = (item.value == biome_id)
                if selected or hover:
                    self._blit_rect(s, GLASS_SEL if selected else GLASS_HOVER, rect, radius=6)
                if selected:
                    self._blit_rect(s, ACCENT_RGBA, (rect.x + 2, rect.y + 5, 2, rect.height - 10), radius=1)
                txt = self.biome_font.render(item.label, True, INK if selected else MUTED)
                s.blit(txt, (rect.x + 11, rect.y + (rect.height - txt.get_height()) // 2))
            elif item.kind == 'toggle':
                enabled = bool(item.value)
                if enabled or hover:
                    self._blit_rect(s, GLASS_SEL if enabled else GLASS_HOVER, rect, radius=7)
                if enabled:
                    self._blit_rect(s, ACCENT_RGBA, (rect.x + 2, rect.y + 7, 2, rect.height - 14), radius=1)
                lbl = self.biome_font.render(item.label, True, INK if enabled else MUTED)
                s.blit(lbl, (rect.x + 11, rect.y + (rect.height - lbl.get_height()) // 2))
                sub = self.micro.render('H', True, SECTION_INK)
                s.blit(sub, (rect.x + 11 + lbl.get_width() + 7, rect.y + (rect.height - sub.get_height()) // 2 + 1))
                # Minimalist pill switch on right side
                sw_w, sw_h = 34, 18
                sw_x = rect.right - sw_w - 10
                sw_y = rect.centery - sw_h // 2
                track_col = (186, 218, 236, 92) if enabled else (214, 228, 238, 28)
                self._blit_rect(s, track_col, (sw_x, sw_y, sw_w, sw_h), radius=9)
                self._blit_rect(s, GLASS_BORDER, (sw_x, sw_y, sw_w, sw_h), radius=9, width=1)
                knob_x = sw_x + sw_w - 15 if enabled else sw_x + 3
                knob_col = ACCENT_RGBA if enabled else (*MUTED, 210)
                self._blit_rect(s, knob_col, (knob_x, sw_y + 3, 12, 12), radius=6)
                state_txt = self.micro.render('ON' if enabled else 'OFF', True, INK if enabled else SECTION_INK)
                s.blit(state_txt, (sw_x - state_txt.get_width() - 8, rect.y + (rect.height - state_txt.get_height()) // 2 + 1))
            else:
                widx = item.value
                selected = (widx == cycle.index)
                if selected or hover:
                    self._blit_rect(s, GLASS_SEL if selected else GLASS_HOVER, rect, radius=7)
                if selected:
                    self._blit_rect(s, ACCENT_RGBA, (rect.x + 2, rect.y + 7, 2, rect.height - 14), radius=1)
                weather_icon(s, widx, (rect.x + 22, rect.centery), color=INK if selected else MUTED)
                s.blit(self.font.render(item.label, True, INK if selected else (216, 222, 226)), (rect.x + 42, rect.y + 4))
                s.blit(self.small.render(item.note, True, MUTED), (rect.x + 42, rect.y + 22))
            if self.open and self.keyboard and idx == self.focus:
                self._blit_rect(s, ACCENT_RGBA, rect.inflate(-1, -1), radius=6, width=1)

        # Clean bottom footer strip
        self._blit_hline(s, GLASS_DIVIDER, 10, PANEL_W - 10, PANEL_H - 28)
        if notice:
            nt = self.small.render(notice, True, INK)
            s.blit(nt, (12, PANEL_H - 22))
        elif cycle.progress < 1.0:
            bar_w = max(4, round(cycle.progress * (PANEL_W - 24)))
            self._blit_rect(s, ACCENT_RGBA, (12, PANEL_H - 14, bar_w, 2), radius=1)
        else:
            ht = self.micro.render('TAB CLOSE  ·  CTRL COLLAPSE  ·  H MONSTERS', True, SECTION_INK)
            s.blit(ht, (12, PANEL_H - 20))
        return s, self.panel
