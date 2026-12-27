"""Interactive desktop viewer for original or reconstructed NPZ policies."""
import sys, tkinter as tk
from tkinter import ttk,filedialog,messagebox
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[2]/'2_PathPlanner';sys.path.insert(0,str(ROOT))
from core.led_rl.environment import LEDGridEnv
from core.led_rl.policy import OpenGoalEnv,PolicyV6
from core.led_rl.constants import Action

class GUI:
    def __init__(self,root):
        self.root=root;root.title('KKWAK RL Simulator — Reconstructed');self.policy=PolicyV6.load(ROOT/'models/ppo_policy_v6_universal_unlocked.npz');self.mode=tk.StringVar(value='Training rules');self.sample=tk.BooleanVar();self.running=False;self.timer=None
        bar=ttk.Frame(root);bar.pack(padx=10,pady=8)
        for name,fn in [('Random map',self.random),('Reset',self.reset),('Load NPZ',self.load),('Step',self.step),('Run',self.run),('Stop',self.stop)]:ttk.Button(bar,text=name,command=fn).pack(side='left')
        ttk.Combobox(root,textvariable=self.mode,values=['Training rules','Deployment rules'],state='readonly').pack();ttk.Checkbutton(root,text='Sample actions (instead of argmax)',variable=self.sample).pack()
        self.canvas=tk.Canvas(root,width=350,height=350,bg='white');self.canvas.pack();self.info=tk.StringVar();ttk.Label(root,textvariable=self.info,justify='left').pack();self.log=tk.Text(root,height=9,width=82);self.log.pack();self.random()
    def random(self):
        e=LEDGridEnv();e.reset();self.grid=e.grid.copy();self.start=e.robot_pos;self.reset()
    def reset(self):
        self.stop();self.env=(LEDGridEnv if self.mode.get()=='Training rules' else OpenGoalEnv)();self.obs,_=self.env.reset(options={'grid':self.grid,'robot_pos':self.start});self.done=False;self.log.delete('1.0','end');self.draw()
    def load(self):
        p=filedialog.askopenfilename(filetypes=[('NPZ','*.npz')]);
        if p:
            try:self.policy=PolicyV6.load(p);self.reset()
            except Exception as e:messagebox.showerror('Model error',str(e))
    def probabilities(self):
        z=self.policy.logits(self.obs)[0];mask=self.env.action_mask();v=np.where(mask,z,-np.inf);p=np.exp(v-v.max());return z,p/p.sum()
    def draw(self):
        self.canvas.delete('all');colors={-1:'#777777',0:'#eeeeee',1:'#e65b55',2:'#eeeeee',3:'#54ae72',4:'#518ed0'}
        for r in range(5):
            for c in range(5):
                x,y=c*70,r*70;self.canvas.create_rectangle(x,y,x+70,y+70,fill=colors[int(self.env.grid[r,c])]);self.canvas.create_text(x+10,y+10,text=f'{r},{c}',anchor='nw')
        pts=[v for r,c in self.env.path for v in (c*70+35,r*70+35)]
        if len(pts)>=4:self.canvas.create_line(*pts,fill='#ba8200',width=4)
        r,c=self.env.robot_pos;self.canvas.create_oval(c*70+18,r*70+18,c*70+52,r*70+52,fill='#202020');z,p=self.probabilities();self.info.set(f'Step {self.env.steps}/40 | Reward {self.env.score:.2f} | Remaining supplies {np.count_nonzero(self.env.grid==4)} | {self.env.last_event}\n'+'   '.join(f'{a.name}: {p[int(a)]:.1%}' for a in Action)+'\nState: 136 features | '+self.mode.get())
    def step(self):
        if self.done:return
        z,p=self.probabilities();a=int(np.random.choice(5,p=p)) if self.sample.get() else int(p.argmax());self.obs,r,t,tr,info=self.env.step(a);self.done=t or tr;self.log.insert('end',f'{self.env.steps}: {Action(a).name} reward={r:.2f} {info["event"]} logits={np.round(z,2)}\n');self.log.see('end');self.draw()
    def stop(self):
        self.running=False
        if self.timer is not None:
            self.root.after_cancel(self.timer);self.timer=None
    def run(self):
        if self.running:return
        self.running=True;self.tick()
    def tick(self):
        if not self.running or self.done:self.running=False;return
        self.timer=None;self.step()
        if not self.done:self.timer=self.root.after(350,self.tick)
        else:self.running=False
if __name__=='__main__':
    root=tk.Tk();GUI(root);root.mainloop()
