"""Record continuous 20-second videos. Install imageio, imageio-ffmpeg, Pillow."""
from pathlib import Path
import os, sys, json, shutil, time
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
sys.path.insert(0,str(ROOT))
if os.environ.get('CROSS_DRL_VIDEO_DEPS'):
    sys.path.insert(0,os.environ['CROSS_DRL_VIDEO_DEPS'])
import imageio.v2 as imageio
import imageio_ffmpeg
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from algorithms.q_learning import QLearningAgent
from environment.sumo_env import IntersectionEnv
MODEL=ROOT/'models/q_learning_lane/seed_42/q_table.npz'
VIDEO_DIR=HERE/'videos'
PROJECT_VIDEO_DIR=ROOT/'demo_videos'
VIDEO_DIR.mkdir(exist_ok=True)
PROJECT_VIDEO_DIR.mkdir(exist_ok=True)
FONT_PATH=os.environ.get('CROSS_DRL_FONT','C:/Windows/Fonts/arial.ttf' if os.name=='nt' else '/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf')

def wait_for_image(path,timeout=10):
    end,previous=time.time()+timeout,0
    while time.time()<end:
        size=path.stat().st_size if path.exists() else 0
        if size and size==previous: return
        previous=size
        time.sleep(0.03)
    raise RuntimeError(f'Screenshot not ready: {path}')

def record(route):
    name=f'q_learning_seed42_medium_{route}_test1000.mp4'
    target=VIDEO_DIR/name
    temporary=VIDEO_DIR/f'continuous_{route}_20s.mp4'
    agent=QLearningAgent(seed=1000,lane_change_control=True,action_count=15)
    agent.load(MODEL)
    agent.epsilon=0.0
    env=IntersectionEnv(render_mode='human',max_steps=300,traffic_density='medium',gui_delay_ms=0,gui_quit_on_end=True,ego_route=route,lane_change_control=True,randomize_ego_spawn=True)
    done=False
    task_end=None
    camera_reset=False
    writer=None
    try:
        observation,info=env.reset(seed=1000,options={'density':'medium','ego_route':route})
        conn=env.connection
        view=conn.gui.getIDList()[0]
        conn.gui.setSchema(view,'real world')
        conn.gui.trackVehicle(view,'ego')
        conn.gui.setZoom(view,800)
        writer=imageio.get_writer(str(temporary),fps=5,codec='libx264',quality=8,macro_block_size=16)
        for step in range(1,101):
            if done and not camera_reset and 'ego' not in conn.vehicle.getIDList():
                conn.gui.trackVehicle(view,'')
                bounds=conn.simulation.getNetBoundary()
                conn.gui.setOffset(view,(bounds[0][0]+bounds[1][0])/2,(bounds[0][1]+bounds[1][1])/2)
                conn.gui.setZoom(view,200)
                camera_reset=True
            frame_path=VIDEO_DIR/f'_continuous_{route}_{step:03}.png'
            conn.gui.screenshot(view,str(frame_path),width=1280,height=720)
            if not done:
                action=int(agent.select_action(observation,info,training=False))
                observation,reward,terminated,truncated,info=env.step(action)
                if terminated or truncated:
                    if not info.get('passed_intersection'):
                        raise RuntimeError(f'{route} did not pass: {info}')
                    done=True
                    task_end=step
                    if 'ego' in conn.vehicle.getIDList():
                        conn.vehicle.setSpeed('ego',-1)
            else:
                conn.simulationStep()
            wait_for_image(frame_path)
            with Image.open(frame_path) as raw:
                frame=raw.convert('RGB').resize((1280,720))
            frame_path.unlink()
            draw=ImageDraw.Draw(frame,'RGBA')
            font=ImageFont.truetype(FONT_PATH,21)
            phase='Q-learning: approaching / crossing' if not done else 'Task passed: continuing traffic simulation'
            lines=['Q-learning | training seed 42 | test seed 1000',f'Exit: {route} | Medium traffic | Simulation: {step} s',phase]
            draw.rounded_rectangle((14,14,1010,122),radius=10,fill=(0,0,0,185))
            for i,line in enumerate(lines):
                draw.text((28,23+i*30),line,font=font,fill='white')
            writer.append_data(np.asarray(frame))
            if step in (70,95):
                frame.save(VIDEO_DIR/f'preview_{route}_{step}.jpg')
        writer.close()
        writer=None
    finally:
        if writer is not None: writer.close()
        env.close()
    reader=imageio_ffmpeg.read_frames(str(temporary),pix_fmt='rgb24')
    meta=next(reader)
    count=sum(1 for _ in reader)
    assert count==100 and abs(meta['fps']-5)<0.01,(count,meta)
    shutil.copy2(temporary,target)
    shutil.copy2(temporary,PROJECT_VIDEO_DIR/name)
    result={'route':route,'frames':count,'fps':meta['fps'],'seconds':count/meta['fps'],'task_passed_step':task_end,'path':str(PROJECT_VIDEO_DIR/name)}
    print(json.dumps(result),flush=True)
    return result

if __name__=='__main__':
    results=[record(route) for route in ('straight','left','right')]
    (VIDEO_DIR/'continuous_20s_metadata.json').write_text(json.dumps(results,indent=2),encoding='utf-8')
