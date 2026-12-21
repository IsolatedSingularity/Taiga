"""Minimalist bottom-left selector with Ctrl-collapsible compact corner pill."""
from dataclasses import dataclass
import math
import pygame
from biomes import BIOME_LABELS

INK = (240, 242, 242)
MUTED = (177, 183, 183)
GROUND = (16, 18, 18)
SURFACE = (29, 32, 32)
SELECTED = (51, 55, 55)
DIVIDER = (36, 40, 40)

BIOME_SHORT = ('Taiga', 'Frozen Lake', 'Alpine Ridge', 'Outpost')

PANEL_W = 284
PANEL_H = 398
PILL_W = 264
PILL_H = 38


def control_rect(size, collapsed: bool = False):
    x = 16 if size[0] < 800 else 24
    margin_b = 16 if size[1] < 540 else 24
    if collapsed:
        return pygame.Rect(x, max(8, size[1] - PILL_H - margin_b), PILL_W, PILL_H)
    return pygame.Rect(x, max(8, size[1] - PANEL_H - margin_b), PANEL_W, PANEL_H)


def weather_icon(s, state, center, color=INK):
    x, y = center
    if state == 0:  # Low sun + halo rays
        pygame.draw.arc(s, color, (x - 8, y - 7, 16, 16), 0, math.pi, 1)
        pygame.draw.line(s, color, (x - 12, y + 2), (x + 12, y + 2))
        for dx, dy in ((0, -13), (-11, -8), (11, -8)):
            pygame.draw.line(s, color, (x + dx * .72, y + dy * .72), (x + dx, y + dy))
    elif state == 1:  # Blue hour twilight horizon arch
        pygame.draw.line(s, color, (x - 12, y + 4), (x + 12, y + 4))
        pygame.draw.arc(s, color, (x - 10, y - 6, 20, 18), 0.15, math.pi - 0.15, 1)
        pygame.draw.circle(s, color, (x + 6, y - 8), 2)
    elif state == 2:  # Quiet snowfall (gentle scattered flakes)
        for dx, dy, r in ((-6, -5, 2), (4, -7, 2), (0, 2, 3), (-7, 6, 2), (7, 5, 2)):
            pygame.draw.circle(s, color, (x + dx, y + dy), r, 1)
    elif state == 3:  # Whiteout blizzard (driving wind + snow)
        for dy in (-6, 0, 6):
            pygame.draw.line(s, color, (x - 11, y + dy), (x + 6, y + dy - 2), 1)
        pygame.draw.circle(s, color, (x + 9, y - 4), 2)
        pygame.draw.circle(s, color, (x + 10, y + 3), 2)
    elif state == 4:  # Cold rain
        pygame.draw.arc(s, color, (x - 9, y - 9, 18, 14), 0, math.pi, 1)
        pygame.draw.line(s, color, (x - 10, y - 2), (x + 10, y - 2))
        for dx in (-6, 0, 6):
            pygame.draw.line(s, color, (x + dx, y + 2), (x + dx - 3, y + 9))
    else:  # Polar night (crescent + stars)
        pygame.draw.arc(s, color, (x - 9, y - 10, 17, 20), .7, 5.5, 1)
        pygame.draw.arc(s, color, (x - 1, y - 12, 13, 18), 2.0, 4.7, 1)
        pygame.draw.circle(s, color, (x + 8, y - 6), 1)
        pygame.draw.circle(s, color, (x + 5, y + 6), 1)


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
        self.font = pygame.font.Font(p, 16)
        self.small = pygame.font.Font(p, 13)
        self.biome_font = pygame.font.Font(p, 13)
        self.open = False
        self.collapsed = False
        self.page = 0
        self.focus = 0
        self.scroll = 0
        self.max_scroll = 0
        self.drag = None
        self.keyboard = False
        self.panel = pygame.Rect(0, 0, PANEL_W, PANEL_H)
        self.content = self.panel.copy()
        self.items = []
        self.revision = 0

    def toggle_open(self):
        """Tab / Esc: free/recapture mouse and focus full selector panel."""
        if self.open:
            self.open = False
        else:
            self.collapsed = False
            self.open = True
            self.focus = 0
        self.revision += 1

    def toggle_minimize(self):
        """Ctrl: toggle cleanly between compact corner pill and expanded panel."""
        if self.collapsed:
            self.collapsed = False
        else:
            self.collapsed = True
            self.open = False
        self.revision += 1

    def toggle(self, page=None):
        self.toggle_open()

    def layout(self, size, cycle, prefs, audio, biome_id=0):
        self.panel = control_rect(size, collapsed=self.collapsed)
        if self.collapsed:
            self.content = pygame.Rect(0, 0, PILL_W, PILL_H)
            self.items = [Item('pill', pygame.Rect(0, 0, PILL_W, PILL_H), 'expand', 'Expand')]
            return
        self.content = pygame.Rect(8, 8, PANEL_W - 16, PANEL_H - 16)
        items = []
        bw = (PANEL_W - 22) // 2
        for i, short_name in enumerate(BIOME_SHORT):
            col = i % 2
            row = i // 2
            rx = 8 + col * (bw + 6)
            ry = 8 + row * 32
            items.append(Item(f'biome{i}', pygame.Rect(rx, ry, bw, 28), 'biome', short_name, i, BIOME_LABELS[i]))
        notes = getattr(cycle, 'descriptions', ('',) * len(cycle.labels))
        row_h = 46
        for i, label in enumerate(cycle.labels):
            ry = 82 + i * (row_h + 2)
            note = notes[i] if i < len(notes) else ''
            items.append(Item(f'state{i}', pygame.Rect(8, ry, PANEL_W - 16, row_h), 'weather', label, i, note))
        self.items = items

    def focusable(self):
        return self.items

    def hovered_index(self, size):
        if not self.open and not self.collapsed:
            return -1
        panel = control_rect(size, collapsed=self.collapsed)
        mx, my = pygame.mouse.get_pos()
        point = (mx - panel.x, my - panel.y)
        for i, item in enumerate(self.items):
            if item.rect.collidepoint(point):
                return i
        return -1

    def handle(self, event, size, cycle, prefs, audio, biome_id=0):
        self.layout(size, cycle, prefs, audio, biome_id)
        if self.collapsed:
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
                return ('biome', it.value) if it.kind == 'biome' else ('state', it.value)
            if event.key in (pygame.K_LEFT, pygame.K_RIGHT):
                step = -1 if event.key == pygame.K_LEFT else 1
                it = self.items[self.focus]
                if it.kind == 'biome':
                    return ('biome', (biome_id + step) % len(BIOME_LABELS))
                return ('state', (cycle.index + step) % len(cycle.labels))
        if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
            self.keyboard = False
            point = (event.pos[0] - self.panel.x, event.pos[1] - self.panel.y)
            for item in self.items:
                if item.rect.collidepoint(point):
                    return ('biome', item.value) if item.kind == 'biome' else ('state', item.value)
            return ('resume', None)
        return None

    def draw(self, size, cycle, prefs, audio, notice='', biome_id=0):
        self.layout(size, cycle, prefs, audio, biome_id)
        s = pygame.Surface(self.panel.size)
        s.fill(GROUND)
        point = pygame.mouse.get_pos()
        point = (point[0] - self.panel.x, point[1] - self.panel.y)

        if self.collapsed:
            hover = pygame.Rect(0, 0, PILL_W, PILL_H).collidepoint(point) and self.open
            if hover:
                pygame.draw.rect(s, SURFACE, (2, 2, PILL_W - 4, PILL_H - 4), border_radius=3)
            weather_icon(s, cycle.index, (20, PILL_H // 2))
            label_text = notice if notice else f'{BIOME_SHORT[biome_id]} · {cycle.labels[cycle.index]}'
            txt = self.small.render(label_text, True, INK)
            s.blit(txt, (38, (PILL_H - txt.get_height()) // 2))
            hint = self.small.render('Ctrl', True, MUTED)
            s.blit(hint, (PILL_W - hint.get_width() - 10, (PILL_H - hint.get_height()) // 2))
            if cycle.progress < 1.0:
                pygame.draw.line(s, INK, (6, PILL_H - 3), (6 + round(cycle.progress * (PILL_W - 12)), PILL_H - 3))
            return s, self.panel

        pygame.draw.line(s, DIVIDER, (8, 75), (PANEL_W - 8, 75))
        for idx, item in enumerate(self.items):
            rect = item.rect
            hover = self.open and rect.collidepoint(point)
            if item.kind == 'biome':
                selected = (item.value == biome_id)
                if selected or hover:
                    pygame.draw.rect(s, SELECTED if selected else SURFACE, rect, border_radius=3)
                txt = self.biome_font.render(item.label, True, INK if selected else MUTED)
                s.blit(txt, (rect.x + 10, rect.y + (rect.height - txt.get_height()) // 2))
                if selected:
                    pygame.draw.circle(s, INK, (rect.right - 10, rect.centery), 2)
            else:
                widx = item.value
                selected = (widx == cycle.index)
                if selected or hover:
                    pygame.draw.rect(s, SELECTED if selected else SURFACE, rect, border_radius=3)
                weather_icon(s, widx, (rect.x + 21, rect.y + 23))
                s.blit(self.font.render(item.label, True, INK), (rect.x + 42, rect.y + 5))
                s.blit(self.small.render(item.note, True, MUTED), (rect.x + 42, rect.y + 24))
                if selected:
                    pygame.draw.circle(s, INK, (rect.right - 11, rect.y + 14), 3)
            if self.open and self.keyboard and idx == self.focus:
                pygame.draw.rect(s, INK, rect.inflate(-2, -2), 1, border_radius=3)

        if notice:
            nt = self.small.render(notice, True, MUTED)
            s.blit(nt, (10, PANEL_H - 22))
        elif cycle.progress < 1.0:
            pygame.draw.line(s, INK, (8, PANEL_H - 5), (8 + round(cycle.progress * (PANEL_W - 16)), PANEL_H - 5))
        else:
            ht = self.small.render('Ctrl to minimize', True, MUTED)
            s.blit(ht, (PANEL_W - ht.get_width() - 10, PANEL_H - 22))
        return s, self.panel
