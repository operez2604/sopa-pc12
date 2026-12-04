import argparse
import hashlib
import json
import os
import statistics
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'historico' / 'pc12'
RESULTS = DATA / 'resultados'
ROWS = {r['archivo']: r for r in json.loads((DATA / 'inventario_verificado.json').read_text(encoding='utf-8'))}
REVIEWED_ROIS = json.loads((DATA / 'roi_revisadas.json').read_text(encoding='utf-8-sig'))
CANDIDATES = [2725, 2739, 2816, 2842, 2850, 2860, 2869, 2878]
# Hand-selected perpendicular face views. Smooth and metal-insert families
# cannot represent different poses of the same assembly.
REFERENCES = [2667, 2668, 2686, 2689, 2691, 2692, 2721, 2722]
COMMON = [2278, 2725, 2739, 2751, 2767, 2789, 2816, 2828, 2833, 2842, 2847]
ZERO_EXTRA = [2664, 2667, 2691, 2710, 2850, 2860, 2869, 2878]


def name(n):
    return f'IMG_{n}.jpg'


def segment(rgb):
    # Find an elongated dark component near the center. Keep the color pixels
    # and a generous margin around it, including the nearby metal junction.
    small = cv2.resize(rgb, (512, 384), interpolation=cv2.INTER_AREA)
    lab = cv2.cvtColor(cv2.GaussianBlur(small, (5, 5), 0), cv2.COLOR_RGB2LAB)
    dark = cv2.inRange(lab, (0, 114, 108), (118, 140, 143))
    dark = cv2.morphologyEx(dark, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    dark = cv2.morphologyEx(dark, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    contours, _ = cv2.findContours(dark, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    choices = []
    for contour in contours:
        area = cv2.contourArea(contour)
        (cx, cy), (rw, rh), _ = cv2.minAreaRect(contour)
        span, thickness = max(rw, rh), min(rw, rh)
        x,y,w,h = cv2.boundingRect(contour)
        if 500 <= area <= 34000 and thickness >= 12 and span >= 75 and span / thickness >= 1.4:
            center_weight = 1 + ((cx - 256) / 98)**2 + ((cy - 192) / 95)**2
            border_weight = .20 if x < 4 or y < 4 or x+w>508 or y+h>380 else 1
            fill = area / (rw*rh)
            choices.append((area * fill * border_weight / center_weight, contour))
    if not choices:
        return None
    return max(choices, key=lambda pair: pair[0])[1] * 4


def prepare(filename, reviewed=True):
    with Image.open(DATA / 'fotos' / filename) as original:
        rgb = np.asarray(ImageOps.exif_transpose(original).convert('RGB'))
    key = Path(filename).stem.removeprefix('IMG_')
    height, width = rgb.shape[:2]
    if reviewed and key in REVIEWED_ROIS:
        left,top,right,bottom,_ = REVIEWED_ROIS[key]
        x0,x1 = round(left*width/200),round(right*width/200)
        y0,y1 = round(top*height/150),round(bottom*height/150)
        crop = rgb[y0:y1,x0:x1]
        return rgb,crop,(x0,y0,x1-x0,y1-y0),None
    contour = segment(rgb)
    if contour is None:
        return rgb, rgb, (0, 0, rgb.shape[1], rgb.shape[0]), None
    x, y, w, h = cv2.boundingRect(contour)
    pad = round(max(w, h) * .25)
    x0, y0, x1, y1 = max(0, x-pad), max(0, y-pad), min(width, x+w+pad), min(height, y+h+pad)
    return rgb, rgb[y0:y1, x0:x1], (x0, y0, x1-x0, y1-y0), contour


def square(crop, side):
    h, w = crop.shape[:2]
    scale = side / max(h, w)
    sh, sw = max(1, round(h * scale)), max(1, round(w * scale))
    y, x = (side-sh)//2, (side-sw)//2
    image = np.zeros((side, side, 3), np.uint8)
    image[:] = (117, 112, 105)
    image[y:y+sh, x:x+sw] = cv2.resize(crop,(sw,sh),interpolation=cv2.INTER_AREA)
    return image, (y,x,sh,sw)


def restore(heat, layout, crop):
    y,x,h,w = layout
    side = 240
    heat = cv2.resize(np.squeeze(heat).astype(np.float32), (side,side))
    return cv2.resize(heat[y:y+h,x:x+w],(crop.shape[1],crop.shape[0]))


def orientation(filename):
    reviewed = REVIEWED_ROIS.get(Path(filename).stem.removeprefix('IMG_'))
    return reviewed[-1] if reviewed else 0


def opencv_map(crop, roi, contour, reviewed):
    if contour is None and not reviewed:
        return None, None
    x,y,w,h = roi
    scale = min(1, 800/max(w,h))
    sw,sh = round(w*scale),round(h*scale)
    small = cv2.resize(crop,(sw,sh),interpolation=cv2.INTER_AREA)
    pixels = cv2.cvtColor(small,cv2.COLOR_RGB2LAB).astype(np.float32)
    delta = pixels-cv2.GaussianBlur(pixels,(0,0),5)
    signal = cv2.GaussianBlur(np.sqrt(delta[:,:,0]**2+.65*(delta[:,:,1]**2+delta[:,:,2]**2)),(0,0),1.5)
    if reviewed:
        # Keep a band around neutral dark material so fine boundary details
        # and the nearby junction are eligible for a response.
        neutral = cv2.inRange(pixels,(0,114,108),(120,140,143))
        mask = cv2.dilate(neutral,np.ones((13,13),np.uint8)).astype(bool)
    else:
        region = np.zeros((sh,sw),np.uint8)
        polygon = np.rint((contour-np.array([x,y]))*scale).astype(np.int32)
        cv2.drawContours(region,[polygon],0,1,-1)
        mask = cv2.erode(region,np.ones((5,5),np.uint8)).astype(bool)
    if not mask.any():
        return None, None
    score = float(np.quantile(signal[mask],.995))
    signal[~mask] = 0
    return score,cv2.resize(signal,(w,h))


def model_runner(method):
    import torch
    torch.set_num_threads(min(4,os.cpu_count() or 1))
    torch.manual_seed(12)
    if method.startswith('winclip'):
        from anomalib.models.image.winclip import torch_model as winclip

        class WinClipBatchFirst(winclip.WinClipModel):
            # Anomalib 2.8 permutes its window batch for older OpenCLIP.
            # OpenCLIP 2.32 expects [windows * images, tokens, channels].
            def _get_window_embeddings(self, feature_map, masks):
                batch_size = feature_map.shape[0]
                index = torch.cat((torch.zeros_like(masks[:1]), masks + 1)).T
                windows = torch.cat([feature_map.index_select(1, row) for row in index])
                visual = self.clip.visual
                tokens = visual.ln_pre(visual.patch_dropout(windows))
                tokens = visual.transformer(tokens)
                pooled, _ = visual._pool(tokens)
                if visual.proj is not None:
                    pooled = pooled @ visual.proj
                return pooled.reshape(len(index), batch_size, -1).transpose(0, 1)

        checkpoint = ROOT / '.cache/clip/vit_b_16_plus_240-laion400m_e31-8fb26589.pt'
        if checkpoint.exists():
            with checkpoint.open('rb') as stream:
                if hashlib.file_digest(stream, 'sha256').hexdigest() != (
                    '8fb26589b9a8bab2e7a683d280e48df89b8e742f3a82132707282620b36facba'
                ):
                    raise ValueError('Checkpoint OpenCLIP incompleto o incorrecto')
            winclip.PRETRAINED = str(checkpoint)
        model = WinClipBatchFirst(class_name='black molded plastic handle with a metal junction', apply_transform=True).eval()
        assert model.clip.visual.transformer.batch_first
        def tensor(image):
            return torch.from_numpy(image.copy()).permute(2,0,1).float()/255
        def predict(image):
            output = model(tensor(image).unsqueeze(0))
            return float(output.pred_score.flatten()[0]),output.anomaly_map.cpu().numpy()
        return model, tensor, predict

    from torchvision.transforms import v2
    normalize = v2.Normalize(mean=(.485,.456,.406),std=(.229,.224,.225))
    def tensor(image):
        return normalize(torch.from_numpy(image.copy()).permute(2,0,1).float()/255)
    if method == 'patchcore':
        from anomalib.models.image.patchcore.torch_model import PatchcoreModel
        model = PatchcoreModel(backbone='resnet18',layers=('layer2','layer3'),num_neighbors=1)
    else:
        from anomalib.models.image.padim.torch_model import PadimModel
        model = PadimModel(backbone='resnet18',layers=('layer1','layer2','layer3'),n_features=16)
    def predict(image):
        output = model.eval()(tensor(image).unsqueeze(0))
        return float(output.pred_score.flatten()[0]),output.anomaly_map.cpu().numpy()
    return model, tensor, predict


def render(result, heat, rgb, roi, threshold, folder):
    x,y,w,h = roi
    # Relative map threshold localizes peaks and is independent of the
    # image-level decision. Clamp tiny areas and record boxes in original px.
    positive = heat[heat>0]
    boxes = []
    display = rgb.copy()
    if positive.size and float(positive.max()) > float(positive.min()):
        lo,hi = float(np.quantile(positive,.35)),float(positive.max())
        scaled = np.clip((heat-lo)/max(hi-lo,1e-8),0,1)
        level = max(.65,float(np.quantile(scaled,.95)))
        mask = np.uint8(scaled>=level)
        colors = cv2.cvtColor(cv2.applyColorMap(np.uint8(scaled*255),cv2.COLORMAP_TURBO),cv2.COLOR_BGR2RGB)
        alpha = (.55*scaled)[:,:,None]
        display[y:y+h,x:x+w] = (display[y:y+h,x:x+w]*(1-alpha)+colors*alpha).astype(np.uint8)
        n,_,stats,_ = cv2.connectedComponentsWithStats(mask)
        for k in sorted(range(1,n),key=lambda k: -stats[k,4])[:5]:
            bx,by,bw,bh,area = map(int,stats[k])
            if area < max(40,w*h*.0005):
                continue
            boxes.append([x+bx,y+by,bw,bh])
            cv2.rectangle(display,(x+bx,y+by),(x+bx+bw-1,y+by+bh-1),(0,255,215),4)
    result['boxes_xywh'] = boxes
    result['veredicto_exploratorio'] = 'DEFECTO' if result['score']>threshold else 'OK'
    photo = Image.fromarray(display)
    photo.thumbnail((720,540))
    photo.save(folder/result['archivo'],quality=90)


def run(method):
    cv2.setNumThreads(min(4,os.cpu_count() or 1))
    folder = RESULTS/method
    folder.mkdir(parents=True,exist_ok=True)
    if method == 'opencv_auto':
        targets = list(ROWS)
    elif method in ('winclip_zero','opencv'):
        targets = list(map(name,COMMON+ZERO_EXTRA))
    else:
        targets = list(map(name,COMMON))
    if not method.startswith('opencv'):
        import torch
        model,to_tensor,predict = model_runner(method)
        with torch.no_grad():
            if method not in ('winclip_zero',):
                refs = REFERENCES[:1] if method=='winclip_few' else REFERENCES
                inputs = torch.stack([
                    to_tensor(square(np.rot90(prepare(name(n))[1],orientation(name(n))),240)[0])
                    for n in refs
                ])
                if method == 'winclip_few':
                    model.setup(reference_images=inputs)
                elif method == 'padim':
                    model.train()(inputs)
                    model.fit()
                else:
                    model.train()(inputs)
                    model.subsample_embedding(sampling_ratio=.10)
            first = targets[0]
            predict(square(np.rot90(prepare(first)[1],orientation(first)),240)[0])
    else:
        _,crop,roi,contour = prepare(targets[0],reviewed=method=='opencv')
        opencv_map(crop,roi,contour,method=='opencv')
    results = []
    for filename in targets:
        start = time.perf_counter()
        reviewed = method != 'opencv_auto' and Path(filename).stem.removeprefix('IMG_') in REVIEWED_ROIS
        rgb,crop,roi,contour = prepare(filename,reviewed=reviewed)
        preprocess = 1000*(time.perf_counter()-start)
        start = time.perf_counter()
        if method.startswith('opencv'):
            score,heat = opencv_map(crop,roi,contour,reviewed)
        else:
            turns = orientation(filename)
            oriented = np.rot90(crop,turns)
            square_rgb,layout = square(oriented,240)
            with torch.inference_mode():
                score,heat = predict(square_rgb)
            heat = np.ascontiguousarray(np.rot90(restore(heat,layout,oriented),-turns))
        infer = 1000*(time.perf_counter()-start)
        result = dict(archivo=filename,grupo=ROWS[filename]['grupo_visual_provisional'],
                      roi_xywh=roi,segmentado=contour is not None,roi_revisada=reviewed,score=score,
                      preproceso_ms=preprocess,inferencia_ms=infer)
        results.append(result)
        if heat is not None:
            np.save(folder/(Path(filename).stem+'.npy'),heat)
        print(method,filename,score,round(infer,2),flush=True)
    # Median on the same 11-image comparison subset is a descriptive
    # demonstration threshold. It is neither calibrated nor an accuracy test.
    scores = [r['score'] for r in results if r['score'] is not None and r['archivo'] in set(map(name,COMMON))]
    threshold = statistics.median(scores) if scores else None
    for result in results:
        result['umbral_demostrativo'] = threshold
        if result['score'] is None:
            result.update(veredicto_exploratorio='REVISAR',boxes_xywh=[])
            continue
        rgb,_,roi,_ = prepare(result['archivo'],reviewed=result['roi_revisada'])
        heat = np.load(folder/(Path(result['archivo']).stem+'.npy'))
        render(result,heat,rgb,roi,threshold,folder)
    (folder/'resultados.json').write_text(json.dumps(results,indent=2,allow_nan=False),encoding='utf-8')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('metodo',choices=['opencv','opencv_auto','winclip_zero','winclip_few','patchcore','padim'])
    run(parser.parse_args().metodo)
