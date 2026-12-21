"""The only persistent UI is the left-hand weather selector."""
from dataclasses import dataclass
import math
import pygame
INK=(240,242,242);MUTED=(177,183,183);GROUND=(16,18,18);SURFACE=(29,32,32);SELECTED=(51,55,55)
DESCRIPTIONS=('Light across dry powder.','Rain on thawing snow.','Moonlight and cold concrete.','Blowing snow and deep wind.')
def control_rect(size):return pygame.Rect(16 if size[0]<800 else 24,size[1]-272-24,272,272)
def icon(s,state,center,color=INK):
    x,y=center
    if state==0:
        pygame.draw.arc(s,color,(x-9,y-9,18,18),0,math.pi,1)
        pygame.draw.line(s,color,(x-13,y+1),(x+13,y+1))
        for dx,dy in ((0,-15),(-13,-10),(13,-10)):pygame.draw.line(s,color,(x+dx*.75,y+dy*.75),(x+dx,y+dy))
    elif state==1:
        pygame.draw.arc(s,color,(x-10,y-9,20,16),0,math.pi,1)
        pygame.draw.line(s,color,(x-11,y-1),(x+11,y-1))
        for dx in (-7,0,7):pygame.draw.line(s,color,(x+dx,y+4),(x+dx-3,y+12))
    elif state==2:
        pygame.draw.arc(s,color,(x-9,y-13,21,26),.7,5.6,1)
        pygame.draw.arc(s,color,(x+1,y-15,16,24),2.,4.7,1)
    else:
        for i in range(6):
            a=i*math.pi/3;dx,dy=math.cos(a),math.sin(a)
            pygame.draw.line(s,color,(x,y),(x+dx*13,y+dy*13))
            for sign in (-1,1):
                b=a+sign*math.pi/3;pygame.draw.line(s,color,(x+dx*8,y+dy*8),(x+dx*8+math.cos(b)*5,y+dy*8+math.sin(b)*5))
def draw_control(surface,font,small,cycle,hover):
    surface.fill(GROUND);icon(surface,cycle.index,(24,27));surface.blit(font.render(cycle.labels[cycle.index],True,INK),(48,14))
@dataclass
class Item:
    key:str
    rect:pygame.Rect
    kind:str
    label:str=''
    value:object=None
    note:str=''
class FieldUI:
    def __init__(self,root):
        p=str(root/'assets'/'InstrumentSans.ttf');self.font=pygame.font.Font(p,18);self.small=pygame.font.Font(p,14)
        self.open=False;self.page=0;self.focus=0;self.scroll=0;self.max_scroll=0;self.drag=None;self.keyboard=False
        self.panel=pygame.Rect(0,0,272,272);self.content=self.panel.copy();self.items=[];self.revision=0
    def toggle(self,page=None):self.open=not self.open;self.focus=0;self.revision+=1
    def layout(self,size,cycle,prefs,audio):
        self.panel=control_rect(size);self.content=pygame.Rect(8,8,256,256)
        self.items=[Item('state'+str(i),pygame.Rect(8,8+i*64,256,60),'weather',label,i,DESCRIPTIONS[i]) for i,label in enumerate(cycle.labels)]
    def focusable(self):return self.items
    def ensure_focus(self):pass
    def visible(self,item):return True
    def handle(self,event,size,cycle,prefs,audio):
        self.layout(size,cycle,prefs,audio)
        if event.type==pygame.KEYDOWN:
            self.keyboard=True
            if event.key in (pygame.K_TAB,pygame.K_UP,pygame.K_DOWN):
                back=event.key==pygame.K_UP or (event.key==pygame.K_TAB and getattr(event,'mod',0)&pygame.KMOD_SHIFT)
                self.focus=(self.focus+(-1 if back else 1))%4;return None
            if event.key in (pygame.K_RETURN,pygame.K_SPACE):return ('state',self.focus)
            if event.key in (pygame.K_LEFT,pygame.K_RIGHT):return ('state',(cycle.index+(-1 if event.key==pygame.K_LEFT else 1))%4)
        if event.type==pygame.MOUSEBUTTONDOWN and event.button==1:
            self.keyboard=False;point=(event.pos[0]-self.panel.x,event.pos[1]-self.panel.y)
            for item in self.items:
                if item.rect.collidepoint(point):return ('state',item.value)
            return ('resume',None)
        return None
    def draw(self,size,cycle,prefs,audio,notice=''):
        self.layout(size,cycle,prefs,audio);s=pygame.Surface(self.panel.size);s.fill(GROUND)
        point=pygame.mouse.get_pos();point=(point[0]-self.panel.x,point[1]-self.panel.y)
        for i,item in enumerate(self.items):
            rect=item.rect;selected=i==cycle.index;hover=self.open and rect.collidepoint(point)
            if selected or hover:pygame.draw.rect(s,SELECTED if selected else SURFACE,rect,border_radius=3)
            icon(s,i,(rect.x+23,rect.y+27));s.blit(self.font.render(item.label,True,INK),(rect.x+48,rect.y+7))
            s.blit(self.small.render(item.note,True,MUTED),(rect.x+48,rect.y+32))
            if selected:pygame.draw.circle(s,INK,(rect.right-12,rect.y+17),3)
            if self.open and self.keyboard and i==self.focus:pygame.draw.rect(s,INK,rect.inflate(-2,-2),1,border_radius=3)
        if cycle.progress<1:pygame.draw.line(s,INK,(8,269),(8+round(cycle.progress*256),269))
        return s,self.panel
