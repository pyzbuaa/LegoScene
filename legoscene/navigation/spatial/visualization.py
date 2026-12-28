"""Calibrated, depth-aware engineering overlays on saved physical RGB-D frames.

Training images stay unchanged. Solid lines pass a recorded depth test; dashed
lines are occluded or have no valid depth. The side panel shows world geometry.
"""
import json
import math
import os
from pathlib import Path
import subprocess

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .io import file_hash, local_file, read, read_lines, write

EDGES = [(i,j) for i in range(8) for j in range(i) if (i ^ j) in (1,2,4)]
ENVIRONMENT_EDGES = ([(i,(i+1)%4) for i in range(4)]
                     + [(i+4,(i+1)%4+4) for i in range(4)]
                     + [(i,i+4) for i in range(4)])
FACES = [[0,2,6,4],[1,3,7,5],[0,1,5,4],[2,3,7,6],[0,1,3,2],[4,5,7,6]]
COLORS = ['#20aa83','#27a5dc','#e7ad35','#a66bcc','#e87951','#6384db','#cf79ae']
FONT = os.environ.get('LEGOSCENE_CJK_FONT', 'NotoSansCJK-Regular.ttc')
SIZE = (1280,800)


def rotation_wxyz(quaternion):
    w,x,y,z = np.asarray(quaternion,dtype=float)
    norm=math.sqrt(w*w+x*x+y*y+z*z)
    if not math.isfinite(norm) or abs(norm-1) > 1e-5:
        raise ValueError('Camera orientation must be a unit wxyz quaternion')
    return np.array([[1-2*(y*y+z*z),2*(x*y-z*w),2*(x*z+y*w)],
                     [2*(x*y+z*w),1-2*(x*x+z*z),2*(y*z-x*w)],
                     [2*(x*z-y*w),2*(y*z+x*w),1-2*(x*x+y*y)]])


def projected_edge(first, second, intrinsic, width, height, near=.05):
    """Near/viewport clip, with perspective-correct edge depths for occlusion."""
    first,second=np.array(first,float),np.array(second,float)
    if max(first[2],second[2]) < near:
        return None
    if first[2] < near:
        first=first+(second-first)*((near-first[2])/(second[2]-first[2]))
    if second[2] < near:
        second=second+(first-second)*((near-second[2])/(first[2]-second[2]))
    p,q=np.asarray(intrinsic)@first,np.asarray(intrinsic)@second
    p,q=p[:2]/p[2],q[:2]/q[2]
    delta=q-p;low,high=0.,1.
    for axis,maximum in ((0,width-1),(1,height-1)):
        if abs(delta[axis])<1e-12:
            if not 0 <= p[axis] <= maximum:
                return None
        else:
            a,b=sorted(((0-p[axis])/delta[axis],(maximum-p[axis])/delta[axis]))
            low,high=max(low,a),min(high,b)
            if low > high:
                return None
    count=max(2,int(math.ceil(np.max(abs(delta*(high-low)))))+1)
    t=np.linspace(low,high,count)
    pixels=p[None,:]+t[:,None]*delta
    depth=1/((1-t)/first[2]+t/second[2])
    return pixels,depth


def draw_projected_corridor(rgb, depth, frame, spec):
    canvas=rgb.convert('RGBA')
    layer=Image.new('RGBA',canvas.size,(0,0,0,0));draw=ImageDraw.Draw(layer)
    position=np.array(frame['camera_pose']['position_m'])
    rotation=rotation_wxyz(frame['camera_pose']['orientation_wxyz'])
    intrinsic=np.array(frame['camera_intrinsics'])
    width,height=canvas.size
    edges = ENVIRONMENT_EDGES if "support_plane" in spec["cells"][0] else EDGES
    for cell in spec['cells']:
        active=cell['id'] in frame.get("containing_cell_ids", [frame["cell_id"]])
        color=(255,179,0) if active else (0,153,221)
        vertices=(np.array(cell['vertices'])-position)@rotation
        for i,j in edges:
            projected=projected_edge(vertices[i],vertices[j],intrinsic,width,height)
            if projected is None:
                continue
            pixels,z=projected
            indices=np.rint(pixels).astype(int)
            indices[:,0]=np.clip(indices[:,0],0,width-1)
            indices[:,1]=np.clip(indices[:,1],0,height-1)
            surface=depth[indices[:,1],indices[:,0]]
            visible=(surface>0)&(z<=surface+.05)
            breaks=np.r_[0,np.flatnonzero(visible[1:]!=visible[:-1])+1,len(pixels)]
            for start,end in zip(breaks,breaks[1:]):
                points=[tuple(p) for p in pixels[start:min(end+1,len(pixels))]]
                if len(points)<2:
                    continue
                if visible[start]:
                    draw.line(points,fill=color+(245 if active else 155,),width=3 if active else 2)
                else:
                    for a in range(0,len(points)-1,12):
                        draw.line(points[a:a+7],fill=color+(125 if active else 80,),width=2 if active else 1)
    return Image.alpha_composite(canvas,layer).convert('RGB')


def font(size):
    try:
        return ImageFont.truetype(FONT, size)
    except OSError:
        return ImageFont.load_default(size=size)


class WorldPanel:
    def __init__(self,spec,rows):
        self.spec=spec
        self.path=np.array([row['root_state'][:3] for row in rows])
        all_points=np.r_[self.path,np.concatenate([cell['vertices'] for cell in spec['cells']])]
        self.center=all_points.mean(0)
        points=self.project_raw(all_points)
        low,high=points.min(0),points.max(0)
        self.scale=min(476/max(high[0]-low[0],1e-4),324/max(high[1]-low[1],1e-4))
        self.middle=(low+high)/2

    def project_raw(self,points):
        points=np.array(points)-self.center
        x,y,z=points.T
        return np.c_[(x+y)*math.sqrt(.5), (y-x)*math.sqrt(.5)*.4-z*.916515]

    def project(self,points):
        return (self.project_raw(points)-self.middle)*self.scale+np.array([280,205])

    def render(self,row):
        panel=Image.new('RGB',(560,440),'#121f30')
        draw=ImageDraw.Draw(panel)
        draw.text((24,15),'三维通道与实际轨迹',font=font(21),fill='#e5edf6')
        edges = ENVIRONMENT_EDGES if "support_plane" in self.spec["cells"][0] else EDGES
        for ci,cell in enumerate(self.spec['cells']):
            vertices=self.project(cell['vertices'])
            active=cell['id'] in row['corridor'].get("containing_cell_ids", [row['corridor']['cell_id']])
            color='#ffb300' if active else COLORS[ci%len(COLORS)]
            for a,b in edges:
                draw.line([tuple(vertices[a]),tuple(vertices[b])],fill=color,width=3 if active else 1)
            label=vertices.mean(0)
            draw.text(tuple(label),cell['id'],font=font(16),fill=color,stroke_width=1,stroke_fill='#121f30')
        path=self.project(self.path[:row['index']+1])
        if len(path)>1:
            draw.line([tuple(p) for p in path],fill='#f0f4fa',width=2)
        start=self.project(self.path[:1])[0]
        draw.ellipse((start[0]-4,start[1]-4,start[0]+4,start[1]+4),fill='#3ad993')
        current=path[-1]
        draw.ellipse((current[0]-6,current[1]-6,current[0]+6,current[1]+6),fill='#ffb300',outline='white',width=2)
        draw.text((24,407),'● 当前机身中心    ━ 已走轨迹',font=font(18),fill='#d8e4f3')
        return panel


def compose_frame(folder,frame,row,spec,panel,task,total_time,states,covered_states):
    with Image.open(local_file(folder,frame['rgb'])) as image:
        rgb=image.convert('RGB')
    depth=np.load(local_file(folder,frame['depth']),allow_pickle=False)
    if depth.shape!=(rgb.height,rgb.width):
        raise ValueError('RGB and depth dimensions differ')
    result=Image.new('RGB',SIZE,'#0b1422')
    image=draw_projected_corridor(rgb,depth,frame,spec)
    resampling=Image.Resampling.LANCZOS if hasattr(Image,'Resampling') else Image.LANCZOS
    result.paste(image.resize((720,720),resampling),(0,80))
    result.paste(panel.render(row),(720,80))
    draw=ImageDraw.Draw(result)
    name={'flat':'平地','under_table':'钻桌','upstairs':'上楼梯','downstairs':'下楼梯'}[task]
    draw.text((23,13),f'{name} · 凸多面体安全通道',font=font(29),fill='white')
    draw.text((760,17),f'原始采集时刻 {frame["time_s"]:05.2f} / {total_time:.2f} s',font=font(21),fill='#d6e3f3')
    draw.text((23,53),'金色：当前通道    蓝色：其他通道',font=font(17),fill='#f8e2ad')
    cell=next((cell for cell in spec['cells'] if cell['id']==row['corridor']['cell_id']), None)
    status='通道内' if row['corridor']['inside'] else '通道外'
    draw.text((746,540),f'{status}  |  当前区域 {cell["id"] if cell else "—"}',font=font(28),fill='#4de0a2' if status=='通道内' else '#ff7272')
    draw.text((746,584),cell.get('label','环境可通行空间') if cell else '无对应环境单元',font=font(22),fill='#ecf2fa')
    draw.text((746,625),f'机身中心高度  {row["root_state"][2]:.2f} m',font=font(21),fill='#d8e4f3')
    draw.text((746,660),f'通道并集边界余量  {row["corridor"]["root_slack_m"]*100:.1f} cm',font=font(21),fill='#d8e4f3')
    draw.text((746,700),f'通道内：{covered_states}/{states} 个保存状态',font=font(18),fill='#9db4ca')
    draw.text((746,738),'实线：深度可见；虚线：遮挡或深度未知',font=font(16),fill='#9db4ca')
    draw.text((746,767),'真实支撑面上的环境通道' if "support_plane" in spec["cells"][0]
              else '机身中心允许空间 · 简化机身包络',font=font(17),fill='#9db4ca')
    return result


def annotate(dataset,output,tasks=('upstairs','downstairs')):
    from .dataset import validate_dataset
    dataset,output=Path(dataset).resolve(),Path(output).resolve()
    summary=validate_dataset(dataset)
    selected=[item for item in read_lines(dataset/'episodes.jsonl') if item['task'] in tasks]
    if set(tasks)-{item['task'] for item in selected}:
        raise ValueError('Requested task is absent from the dataset')
    if len({item['task'] for item in selected})!=len(selected):
        raise ValueError('Select a dataset with one episode per task')
    output.mkdir(parents=True,exist_ok=False)
    manifest={'source_dataset':str(dataset),'dataset_metadata_sha256':file_hash(dataset/'metadata.json'),
              'kind':'postprocessed engineering projection; original training images unchanged',
              'projection':'recorded ROS camera pose and 3x3 intrinsics; near-plane and viewport clipping',
              'depth_test':'distance_to_image_plane; solid if edge depth <= valid depth + 0.05 m; otherwise dashed',
              'playback':'10 fps at original frame order; HUD timestamps use recorded times',
              'dataset_verification':summary,'tasks':{}}
    for item in selected:
        task=item['task'];folder=local_file(dataset,item['frames']).parent
        frames=read_lines(folder/'frames.jsonl');rows=read_lines(folder/'steps.jsonl')
        spec=read(local_file(dataset,item['corridor']))
        covered_states=sum(row['corridor']['inside'] for row in rows)
        panel=WorldPanel(spec,rows)
        video=output/f'{task}_corridor.mp4'
        command=['ffmpeg','-v','error','-n','-f','rawvideo','-pixel_format','rgb24','-video_size',f'{SIZE[0]}x{SIZE[1]}',
                 '-framerate','10','-i','pipe:0','-an','-c:v','libx264','-preset','fast','-crf','20','-threads','2',
                 '-pix_fmt','yuv420p','-movflags','+faststart',str(video)]
        print(f'[Overlay] {task}: {len(frames)} frames -> {video}',flush=True)
        previews=[]
        with subprocess.Popen(command,stdin=subprocess.PIPE) as process:
            try:
                for i,frame in enumerate(frames):
                    row=rows[frame['state_index']]
                    result=compose_frame(folder,frame,row,spec,panel,task,item['duration_s'],len(rows),covered_states)
                    process.stdin.write(result.tobytes())
                    if i in (len(frames)//5,len(frames)//2,4*len(frames)//5):
                        path=output/f'{task}_{i:04d}.jpg';result.save(path,quality=94);previews.append(path.name)
                    if i%100==0:print(f'[Overlay] {task} {i+1}/{len(frames)}',flush=True)
            finally:
                process.stdin.close()
            if process.wait():raise RuntimeError('FFmpeg overlay encoding failed')
        manifest['tasks'][task]={'episode_id':item['episode_id'],'video':video.name,'frames':len(frames),
                                 'duration_s':item['duration_s'],'previews':previews,'video_sha256':file_hash(video)}
    manifest['source_code_sha256']=file_hash(__file__)
    write(output/'manifest.json',manifest)
    return manifest
