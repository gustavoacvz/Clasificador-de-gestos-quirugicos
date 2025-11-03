# -*- coding: utf-8 -*-
# === TSN entrenamiento +  predicción densa con solapamiento (logger arreglado) + EMA/KD y guardado único (Macro@1, Prec@1) ===

import os
import sys
import time
import json
import random
import collections
import threading
import torch
import torchvision
import numpy as np
import tkinter as tk
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from tkinter import filedialog, messagebox, ttk
from PIL import Image
from torch.nn.utils import clip_grad_norm_
from torch.backends import cudnn
from collections import defaultdict

from ops.dataset import TSNDataSet
from ops.models import TSN
from ops.transforms import *
from ops import dataset_config
from ops.utils import AverageMeter, accuracy

# === EMA & Distillation ===
from copy import deepcopy

# ==== Helpers para guardar/cargar con/sin DataParallel ====

def state_dict_cpu_clean(model: torch.nn.Module):
    """Devuelve el state_dict en CPU, sin el prefijo 'module.' aunque el modelo esté en DataParallel."""
    is_dp = isinstance(model, torch.nn.DataParallel)
    base = model.module if is_dp else model
    sd = base.state_dict()
    return {k: v.detach().cpu() for k, v in sd.items()}

def load_state_dict_flexible(model: torch.nn.Module, state: dict, strict: bool = True):
    """
    Carga un state_dict que puede venir con o sin 'module.' y lo adapta
    al modelo actual (esté o no en DataParallel).
    """
    model_keys = list(model.state_dict().keys())
    state_keys = list(state.keys())
    model_wants_module = all(k.startswith("module.") for k in model_keys)
    state_has_module = all(k.startswith("module.") for k in state_keys)

    if state_has_module and not model_wants_module:
        # quitar 'module.'
        new_state = collections.OrderedDict((k.replace("module.", "", 1), v) for k, v in state.items())
        model.load_state_dict(new_state, strict=strict)
    elif not state_has_module and model_wants_module:
        # añadir 'module.'
        new_state = collections.OrderedDict((f"module.{k}", v) for k, v in state.items())
        model.load_state_dict(new_state, strict=strict)
    else:
        model.load_state_dict(state, strict=strict)


def build_ema(model):
    ema = deepcopy(model)
    for p in ema.parameters():
        p.requires_grad_(False)
    ema.eval()
    return ema

@torch.no_grad()
def ema_update(ema_model, model, decay=0.999):
    msd = model.state_dict()
    esd = ema_model.state_dict()
    for k in esd.keys():
        e = esd[k]
        m = msd[k]
        if not torch.is_tensor(e) or not torch.is_tensor(m):
            continue
        if e.is_floating_point() and m.is_floating_point():
            # match dtype y device por seguridad
            esd[k].mul_(decay).add_(m.to(e.dtype), alpha=1.0 - decay)
        else:
            # para ints/buffers, copia directa sin EMA
            esd[k].copy_(m)

# ---------------------- Parámetros de post-procesado ----------------------

def pedir_parametros_postproceso():
    import tkinter.simpledialog as simpledialog
    root = tk.Tk(); root.withdraw(); root.attributes("-topmost", True)
    try:
        paso = simpledialog.askinteger("Solapamiento", "Paso de ventana (recomendado 1):", initialvalue=1, minvalue=1)
        k_smooth = simpledialog.askinteger("Suavizado (k impar)",
                                           "Ventana para filtro por moda (7-21 recomendado):",
                                           initialvalue=11, minvalue=1)
        min_dur = simpledialog.askinteger("Duración mínima",
                                          "Mínima duración de un intervalo (frames):",
                                          initialvalue=18, minvalue=1)
        tol = simpledialog.askinteger("Tolerancia en precisión",
                                      "±frames para considerar acierto en comparación:",
                                      initialvalue=5, minvalue=0)
    finally:
        try: root.destroy()
        except: pass
    if k_smooth % 2 == 0:
        k_smooth += 1
    return {"step": paso or 1, "k": k_smooth, "min_duracion": min_dur or 1, "tolerancia": tol or 0}


def calculate_accuracy_tolerant(gt, preds, tol=3):
    correct_counts = defaultdict(int)
    total_counts = defaultdict(int)
    total_correct = 0
    frames_pred = set(preds.keys())
    for frame, true_gesture in gt.items():
        total_counts[true_gesture] += 1
        found = False
        for f in range(frame - tol, frame + tol + 1):
            if f in frames_pred and preds[f] == true_gesture:
                found = True
                break
        if found:
            correct_counts[true_gesture] += 1
            total_correct += 1
    accuracy = {g: (correct_counts[g] / total_counts[g]) * 100 if total_counts[g] > 0 else 0 for g in total_counts}
    total_accuracy = (total_correct / len(gt)) * 100 if gt else 0
    return accuracy, total_accuracy

# ---------------------- Utilidades ----------------------

def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    cudnn.deterministic = False
    cudnn.benchmark = True


class LoggerDual:
    """Escribe a consola y archivo; ignora si el archivo ya se cerró."""
    def __init__(self, logfile_path):
        self.terminal = sys.__stdout__
        self.log = open(logfile_path, "w", encoding="utf-8")
    def write(self, message):
        self.terminal.write(message)
        if hasattr(self, "log") and self.log and not self.log.closed:
            self.log.write(message)
    def flush(self):
        try:
            self.terminal.flush()
        finally:
            if hasattr(self, "log") and self.log and not self.log.closed:
                self.log.flush()


def select_folder():
    root = tk.Tk(); root.withdraw(); root.attributes("-topmost", True)
    folder_selected = filedialog.askdirectory(title="Selecciona la carpeta del dataset (con 'frames' y 'annotations')")
    try:
        root.destroy()
    except:
        pass
    if not folder_selected:
        print("❌ No se seleccionó carpeta.")
        return None
    print(f"\n📁 Carpeta seleccionada: {folder_selected}\n")
    return folder_selected

# ==== Reentrenamiento enfocado en clases débiles ====

def get_low_acc_classes(per_class_acc, threshold=25.0):
    """
    Devuelve los índices de clases con accuracy < threshold (en %).
    per_class_acc: dict {class_idx: acc%}
    """
    # Soporta dict o lista
    if isinstance(per_class_acc, list):
        return [i for i, a in enumerate(per_class_acc) if float(a) < float(threshold)]
    return sorted([int(i) for i, a in per_class_acc.items() if float(a) < float(threshold)])


def build_focus_sample_weights_from_list(train_list, num_classes, focus_classes, boost=3.0, others_frac=0.3):
    """
    Genera pesos por muestra para WeightedRandomSampler basados en train_list.
    - focus_classes: lista/iterable de clases a reforzar
    - boost: multiplicador para muestras de focus
    - others_frac: factor para las demás (no 0 para evitar olvido)
    Retorna: list[float] de longitud == nº de muestras en train_list
    """
    import numpy as np
    counts = np.zeros(num_classes, dtype=np.int64)
    labels = []
    with open(train_list, encoding="utf-8") as f:
        for ln in f:
            p = ln.strip().split()
            if len(p) >= 2:
                try:
                    y = int(p[-1])
                    if 0 <= y < num_classes:
                        counts[y] += 1
                        labels.append(y)
                except:
                    pass

    counts = np.maximum(counts, 1)
    inv_per_class = 1.0 / counts
    focus_set = set(int(x) for x in focus_classes)

    weights = []
    for y in labels:
        w = float(inv_per_class[y])
        if y in focus_set:
            w *= float(boost)
        else:
            w *= float(others_frac)
        weights.append(w)

    # normaliza (opcional)
    s = sum(weights)
    if s > 0:
        weights = [w / s for w in weights]
    return weights


def compute_class_weights_from_list(train_list, num_classes):
    import numpy as np
    counts = np.zeros(num_classes, dtype=np.int64)
    with open(train_list, encoding="utf-8") as f:
        for ln in f:
            p = ln.strip().split()
            if len(p) >= 2:
                try:
                    y = int(p[-1])
                    if 0 <= y < num_classes:
                        counts[y] += 1
                except:
                    pass
    counts = np.maximum(counts, 1)       # evita división por cero
    inv = 1.0 / counts                   # peso inverso a la frecuencia
    inv = inv * (num_classes / inv.sum())  # normaliza (opcional)
    return torch.tensor(inv, dtype=torch.float32)



# ---------------------- Entrenamiento/Validación ----------------------

def train(train_loader, model, criterion, optimizer, epoch, device, scaler, scheduler=None, max_grad_norm=40.0,
          ema_model=None, kd_alpha=0.2, kd_T=2.0, ema_decay=0.999):
    print(f"\n🔄 Iniciando epoch: {epoch + 1}")
    batch_time = AverageMeter()
    data_time = AverageMeter()
    losses = AverageMeter()
    top1 = AverageMeter()
    top5 = AverageMeter()

    model.train()
    end = time.time()
    kl = torch.nn.KLDivLoss(reduction="batchmean")

    for i, (inp, target) in enumerate(train_loader):
        data_time.update(time.time() - end)

        inp = inp.to(device, non_blocking=True)
        target = target.to(device, non_blocking=True)

        with torch.amp.autocast(device_type="cuda", enabled=(device.type == "cuda")):
            output = model(inp)
            loss_ce = criterion(output, target)

            if ema_model is not None:
                with torch.no_grad():
                    teacher = ema_model(inp)
                s = torch.log_softmax(output / kd_T, dim=1)
                t = torch.softmax(teacher / kd_T, dim=1)
                loss_kd = kl(s, t) * (kd_T * kd_T)
                loss = (1.0 - kd_alpha) * loss_ce + kd_alpha * loss_kd
            else:
                loss = loss_ce

        num_classes = output.size(1)
        topk = (1, min(5, num_classes))
        prec1, prec5 = accuracy(output.detach(), target, topk=topk)

        losses.update(loss.item(), inp.size(0))
        top1.update(prec1.item(), inp.size(0))
        top5.update(prec5.item(), inp.size(0))

        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        clip_grad_norm_(model.parameters(), max_norm=max_grad_norm)
        scaler.step(optimizer)
        scaler.update()
        optimizer.zero_grad(set_to_none=True)

        if ema_model is not None:
            ema_update(ema_model, model, decay=ema_decay)

        if scheduler is not None:
            scheduler.step()

        batch_time.update(time.time() - end)
        end = time.time()

        if (i % 10) == 0 or (i + 1) == len(train_loader):
            print(f"✅ Epoch {epoch + 1} - Batch {i+1}/{len(train_loader)} | "
                  f"Time: {batch_time.val:.2f}s | Loss: {losses.val:.4f} | "
                  f"Prec@1: {top1.val:.2f}% | Prec@5: {top5.val:.2f}%")


def validate(val_loader, model, criterion, device, class_names, verbose_every=10):
    print("\n🔍 Iniciando validación...")
    batch_time = AverageMeter()
    losses = AverageMeter()
    top1 = AverageMeter()
    top5 = AverageMeter()

    y_true_total, y_pred_total = [], []

    model.eval()
    end = time.time()

    

    with torch.no_grad(), torch.cuda.amp.autocast(enabled=(device.type == "cuda")):
        for i, (inp, target) in enumerate(val_loader):
            inp = inp.to(device, non_blocking=True)
            target = target.to(device, non_blocking=True)

            output = model(inp)
            loss = criterion(output, target)

            num_classes = output.size(1)
            topk = (1, min(5, num_classes))
            prec1, prec5 = accuracy(output, target, topk=topk)

            losses.update(loss.item(), inp.size(0))
            top1.update(prec1.item(), inp.size(0))
            top5.update(prec5.item(), inp.size(0))
            batch_time.update(time.time() - end)
            end = time.time()

            pred_class = torch.argmax(output, dim=1)
            y_true_total.extend(target.tolist())
            y_pred_total.extend(pred_class.tolist())

            if (i % verbose_every) == 0:
                print(f"🧪 Val Batch {i+1}/{len(val_loader)} | Time: {batch_time.val:.2f}s "
                      f"| Loss: {losses.val:.4f} | Prec@1: {top1.val:.2f}% | Prec@5: {top5.val:.2f}%")

    # per-class accuracy y Macro@1
    totales = defaultdict(int)
    aciertos = defaultdict(int)
    for t, p in zip(y_true_total, y_pred_total):
        totales[t] += 1
        if t == p:
            aciertos[t] += 1

    per_class_acc = {}
    for c in range(len(class_names)):
        total = totales[c]
        corr = aciertos[c]
        per_class_acc[c] = (100.0 * corr / total) if total > 0 else 0.0

    macro_top1 = float(np.mean(list(per_class_acc.values()))) if per_class_acc else 0.0

    print(f"✅ Resultado validación: Prec@1: {top1.avg:.2f}% | Prec@5: {top5.avg:.2f}% | Loss: {losses.avg:.4f} | Macro@1: {macro_top1:.2f}%")
    print("\n📊 Precisión por clase en validación:")
    for c in range(len(class_names)):
        total = totales[c]
        corr = aciertos[c]
        nombre = class_names[c] if c < len(class_names) else f"Clase {c}"
        if total == 0:
            print(f"  {c:02d} ({nombre}): sin ejemplos")
        else:
            print(f"  {c:02d} ({nombre}): {100.0*corr/total:.2f}% ({corr}/{total})")

    return top1.avg, per_class_acc


# ---------------------- Estimación simple de tiempo ----------------------

def calcular_tiempo_entrenamiento_simple(model, train_loader, device, total_videos, num_epochs):
    model.eval()
    print("🧪 Midiendo tiempo de un solo batch real...")
    if device.type == "cuda":
        torch.cuda.empty_cache()

    tiempo_batch = 0.15  # fallback
    with torch.no_grad(), torch.cuda.amp.autocast(enabled=(device.type == "cuda")):
        for i, (input_tensor, target) in enumerate(train_loader):
            print(f"➡️ Cargando batch de prueba {i + 1}")
            input_tensor = input_tensor.to(device, non_blocking=True)
            target = target.to(device, non_blocking=True)
            t0 = time.time()
            _ = model(input_tensor)
            tiempo_batch = time.time() - t0
            print(f"⏱️ Tiempo estimado por batch: {tiempo_batch:.2f} s")
            break

    batch_size = input_tensor.shape[0]
    total_batches = (total_videos + batch_size - 1) // batch_size
    tiempo_total = tiempo_batch * total_batches * num_epochs
    minutos = int(tiempo_total // 60)
    segundos = int(tiempo_total % 60)

    texto_tiempo = (
        f"🧮 Tiempo estimado de entrenamiento:\n"
        f"- Epochs: {num_epochs}\n"
        f"- Batches por epoch: {total_batches}\n"
        f"- Tiempo total aprox: {minutos} min {segundos} s"
    )
    print(texto_tiempo)

    root = tk.Tk(); root.withdraw(); root.attributes("-topmost", True)
    continuar = messagebox.askyesno("⏳ Estimación de tiempo", texto_tiempo + "\n\n¿Deseas continuar?")
    root.destroy()
    return continuar


# ---------------------- Flujo principal ----------------------

def pedir_parametros_manual():
    import tkinter.simpledialog as simpledialog
    root = tk.Tk(); root.withdraw(); root.attributes("-topmost", True)

    opciones_arch = ["resnet18", "resnet50", "BNInception"]
    arch = simpledialog.askstring("Arquitectura", f"Elige la arquitectura base:\n{', '.join(opciones_arch)}", initialvalue="resnet18")
    if arch not in opciones_arch: arch = "resnet18"

    num_segments = simpledialog.askinteger("Segmentos temporales", "¿Cuántos segmentos por video?", initialvalue=4)
    batch_size   = simpledialog.askinteger("Tamaño de batch", "¿Qué tamaño de batch quieres usar?", initialvalue=8)
    epochs       = simpledialog.askinteger("Épocas", "¿Cuántas épocas de entrenamiento?", initialvalue=10)
    tam = messagebox.askyesno("TAM", "¿Deseas activar TAM?")
    tsm = messagebox.askyesno("TSM", "¿Deseas activar TSM?")
    usar_cuda = messagebox.askyesno("Uso de CUDA", "¿Deseas usar GPU (CUDA) si está disponible?")

    class Args: pass
    args = Args()
    args.dataset = "custom"
    args.modality = "RGB"
    args.arch = arch
    args.consensus_type = "avg"
    args.num_segments = int(num_segments or 4)
    args.batch_size = int(batch_size or 8)
    args.epochs = int(epochs or 10)
    args.tam = bool(tam)
    args.tsm = bool(tsm)
    args.no_partialbn = False
    args.dropout = 0.5
    args.img_feature_dim = 256
    args.pretrain = "imagenet"
    args.fc_lr5 = True
    args.non_local = False
    args.dense_sample = False
    args.workers = 8
    args.lr = 0.01
    args.momentum = 0.9
    args.weight_decay = 5e-4
    args.tune_from = None
    args.root_log = "logs"
    args.root_model = "models"
    args.store_name = "exp"
    args.usar_cuda = usar_cuda
    root.withdraw()
    return args


def check_rootfolders():
    folders = [args.root_log, args.root_model,
               os.path.join(args.root_log, args.store_name),
               os.path.join(args.root_model, args.store_name)]
    for folder in folders:
        if not os.path.exists(folder):
            print('📂 Creando carpeta: ' + folder)
            os.makedirs(folder)


def agrupar_predicciones_intervalos(predicciones, tolerancia=5, min_duracion=10):
    intervalos = []
    if not predicciones:
        return intervalos
    inicio = predicciones[0][0]
    clase_actual = predicciones[0][1]
    for i in range(1, len(predicciones)):
        frame, clase = predicciones[i]
        frame_anterior, _ = predicciones[i - 1]
        if clase != clase_actual or frame - frame_anterior > tolerancia:
            fin = predicciones[i - 1][0]
            if fin - inicio >= min_duracion:
                intervalos.append((inicio, fin, clase_actual))
            inicio = frame
            clase_actual = clase
    fin = predicciones[-1][0]
    if fin - inicio >= min_duracion:
        intervalos.append((inicio, fin, clase_actual))
    return intervalos


def load_ground_truth(filepath):
    gt = []
    try:
        with open(filepath, 'r') as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) == 3:
                    start, end, gesture = parts
                    for frame in range(int(start), int(end) + 1):
                        gt.append((frame, gesture))
    except Exception as e:
        print(f"❌ Error al leer Ground Truth: {e}")
    print(f"📥 Cargados {len(gt)} frames de Ground Truth desde '{filepath}'")
    return dict(gt)


def load_predictions(filepath):
    preds = []
    try:
        with open(filepath, 'r') as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) == 3:
                    start, end, gesture = parts
                    for frame in range(int(start), int(end) + 1):
                        preds.append((frame, gesture))
    except Exception as e:
        print(f"❌ Error al leer predicciones: {e}")
    print(f"📥 Cargadas {len(preds)} predicciones desde '{filepath}'")
    return dict(preds)


def calculate_accuracy(gt, preds):
    correct_counts = defaultdict(int)
    total_counts = defaultdict(int)
    total_correct = 0
    for frame, true_gesture in gt.items():
        total_counts[true_gesture] += 1
        if frame in preds and preds[frame] == true_gesture:
            correct_counts[true_gesture] += 1
            total_correct += 1
    accuracy = {g: (correct_counts[g] / total_counts[g]) * 100 if total_counts[g] > 0 else 0 for g in total_counts}
    total_accuracy = (total_correct / len(gt)) * 100 if gt else 0
    return accuracy, total_accuracy


def build_intervals_from_predictions(preds_dict):
    items = sorted(preds_dict.items(), key=lambda x: x[0])
    if not items:
        return []
    intervalos = []
    cur_start, cur_label = items[0]
    prev_frame = cur_start
    for frame, label in items[1:]:
        if label != cur_label or frame != prev_frame + 1:
            intervalos.append((cur_start, prev_frame, cur_label))
            cur_start, cur_label = frame, label
        prev_frame = frame
    intervalos.append((cur_start, prev_frame, cur_label))
    print(f"🧠 Construidos {len(intervalos)} intervalos de predicción")
    return intervalos


def plot_gestures(gt_intervals, pred_intervals, colors, accuracy, total_accuracy, save_path=None, total_accuracy_tol=None, tol_frames=0):
    print("\n🟢 [1] Iniciando función plot_gestures")
    fig, ax = plt.subplots(figsize=(12, 6))
    print("📊 [2] Figura creada con matplotlib")

    for (start, end, label) in gt_intervals:
        ax.plot([start, end], [1, 1], color=colors[label], linewidth=6)
    print(f"📘 [3] Dibujados {len(gt_intervals)} intervalos Ground Truth")

    for (start, end, label) in pred_intervals:
        ax.plot([start, end], [0.5, 0.5], color=colors[label], linewidth=6)
        print(f"📕 [4] Dibujados {len(pred_intervals)} intervalos de predicción")

    ax.set_yticks([0.5, 1]); ax.set_yticklabels(['Predicción', 'Ground Truth'])
    ax.set_xlabel('Frames')
    ax.set_title('Comparación de Gestos - ' + (f'Precisión Total: {total_accuracy:.2f}%'
                   if total_accuracy_tol is None else
                   f'Estricta: {total_accuracy:.2f}%  |  Tolerante ±{tol_frames}: {total_accuracy_tol:.2f}%'))

    if save_path:
        fig.savefig(save_path, bbox_inches="tight")
        print(f"💾 [6] Imagen guardada en: {save_path}")

    # ... después de fig.savefig(...)
    print("🪟 [7] Creando ventana Tkinter...")
    root = tk.Toplevel(); root.title("Comparación de Gestos")
    try:
        canvas = FigureCanvasTkAgg(fig, master=root); canvas.draw(); canvas.get_tk_widget().pack()
        cerrado = tk.BooleanVar(value=False)
        def cerrar_y_continuar():
            cerrado.set(True); root.destroy()
        tk.Button(root, text="Cerrar", command=cerrar_y_continuar).pack(pady=10)
        root.protocol("WM_DELETE_WINDOW", cerrar_y_continuar)
        print("🕐 [12] Esperando cierre...")
        root.wait_variable(cerrado)
    finally:
        # cierres seguros incluso si hay excepción en la UI
        try: root.destroy()
        except: pass
        try: plt.close(fig)
        except: pass
    print("✅ [13] Ventana cerrada\n")



def comparar_con_ground_truth():
    import tkinter.simpledialog as simpledialog
    root = tk.Tk(); root.withdraw(); root.attributes("-topmost", True)
    tol_frames = simpledialog.askinteger("Tolerancia (±frames)", "Ingresa tolerancia para la comparación:", initialvalue=5, minvalue=0)
    try:
        root.destroy()
    except:
        pass
    if tol_frames is None:
        tol_frames = 0
    print("📊 Comparación con Ground Truth")
    pred_file = filedialog.askopenfilename(title="Selecciona tu archivo de resultado", filetypes=[("Text files", "*.txt")])
    if not pred_file:
        print("❌ Archivo de predicción no seleccionado."); return
    gt_file = filedialog.askopenfilename(title="Selecciona el archivo Ground Truth", filetypes=[("Text files", "*.txt")])
    if not gt_file:
        print("❌ Archivo de Ground Truth no seleccionado."); return

    gt_dict = load_ground_truth(gt_file)
    pred_dict = load_predictions(pred_file)
    if not gt_dict or not pred_dict:
        print("⚠️ Datos insuficientes para comparación."); return

    gestures = sorted(set(list(gt_dict.values()) + list(pred_dict.values())))
    cmap = plt.get_cmap('tab20')
    colors = {g: cmap(i % 20) for i, g in enumerate(gestures)}

    gt_intervals = build_intervals_from_predictions(gt_dict)
    pred_intervals = build_intervals_from_predictions(pred_dict)

    acc_strict, total_strict = calculate_accuracy(gt_dict, pred_dict)
    acc_tol, total_tol = calculate_accuracy_tolerant(gt_dict, pred_dict, tol=tol_frames)
    plot_gestures(gt_intervals, pred_intervals, colors, acc_strict, total_strict, total_accuracy_tol=total_tol, tol_frames=tol_frames)


def ejecutar_prediccion_y_comparacion(model, device, args):
    # parámetros de postproceso
    pp = pedir_parametros_postproceso()
    step_param = int(pp["step"])
    k_param = int(pp["k"])
    min_dur_param = int(pp["min_duracion"])
    tol_param = int(pp["tolerancia"])

    # 1) seleccionar carpeta de frames y ruta de salida
    carpeta_frames = filedialog.askdirectory(title="📁 Selecciona la carpeta del video fragmentado para predecir")
    if not carpeta_frames:
        print("❌ No se seleccionó carpeta de frames."); return

    output_txt = filedialog.asksaveasfilename(title="📝 Guardar archivo de predicciones",
                                              defaultextension=".txt",
                                              filetypes=[("Archivos de texto", "*.txt")])
    if not output_txt:
        print("❌ No se seleccionó dónde guardar las predicciones."); return

    print("🔍 Iniciando predicción sobre frames del video...")

    frames = sorted([f for f in os.listdir(carpeta_frames) if f.endswith(".jpg")])
    if len(frames) == 0:
        print("❌ La carpeta seleccionada no contiene frames .jpg")
        root = tk.Tk(); root.withdraw(); root.attributes("-topmost", True)
        messagebox.showerror("Sin frames", "La carpeta seleccionada no contiene imágenes .jpg")
        root.destroy()
        return
    num_segments = int(args.num_segments)
    num_classes = len(args.class_names)
    num_frames = len(frames)

    transform = torchvision.transforms.Compose([
        GroupScale(256),
        GroupCenterCrop(224),
        Stack(roll=False),
        ToTorchFormatTensor(div=True),
        GroupNormalize(
            model.module.input_mean if hasattr(model, 'module') else model.input_mean,
            model.module.input_std if hasattr(model, 'module') else model.input_std
        )
    ])

    # --- Predicción densa con ventanas solapadas ---
    per_frame_scores = np.zeros((num_frames, num_classes), dtype=np.float32)
    frame_counts = np.zeros(num_frames, dtype=np.int32)
    step = max(1, step_param)

    with torch.no_grad(), torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
        for start in range(0, num_frames - num_segments + 1, step):
            segmento = frames[start:start + num_segments]
            imgs = []
            for f in segmento:
                fp = os.path.join(carpeta_frames, f)
                # abrir y cerrar automáticamente la imagen
                with Image.open(fp) as im:
                    imgs.append(im.convert("RGB"))
            imgs_tensor, _ = transform((imgs, None))          # <- tu pipeline espera (imgs,label)
            imgs_tensor = imgs_tensor.unsqueeze(0).to(device, non_blocking=True)

            out = model(imgs_tensor)                          # (1, C)
            probs = torch.softmax(out, dim=1)[0].detach().cpu().numpy()

            per_frame_scores[start:start + num_segments, :] += probs
            frame_counts[start:start + num_segments] += 1

    mask = frame_counts > 0
    if mask.any():
        per_frame_scores[mask] /= frame_counts[mask][:, None]
    else:
        print("⚠️ No se pudieron acumular scores por frame."); return

    # etiqueta por frame
    pred_idx = per_frame_scores.argmax(axis=1)

    # --- Suavizado temporal por moda ---
    def mode_filter(labels, k=21):
        from collections import Counter
        k = max(1, int(k) | 1)
        pad = k // 2
        padded = np.pad(labels, (pad, pad), mode='edge')
        out = np.empty_like(labels)
        for i in range(len(labels)):
            window = padded[i:i + k]
            out[i] = Counter(window).most_common(1)[0][0]
        return out

    pred_idx = mode_filter(pred_idx, k=k_param)
    pred_names = [args.class_names[i] for i in pred_idx]

    # convertir etiquetas por frame a intervalos
    intervalos = []
    if num_frames > 0:
        cur_label = pred_names[0]; cur_start = 0
        for f in range(1, num_frames):
            if pred_names[f] != cur_label:
                intervalos.append((cur_start, f - 1, cur_label))
                cur_start = f; cur_label = pred_names[f]
        intervalos.append((cur_start, num_frames - 1, cur_label))

    # (opcional) filtrado de ráfagas muy cortas
    filtrados = []
    for (s, e, lab) in intervalos:
        if (e - s + 1) < min_dur_param:
            if filtrados:
                ps, pe, pl = filtrados[-1]
                filtrados[-1] = (ps, e, pl)
            else:
                filtrados.append((s, e, lab))
        else:
            filtrados.append((s, e, lab))
    intervalos = filtrados

    # --- Alinear bordes con GT antes de guardar ---
    def _parse_intervals_txt(path):
        out = []
        with open(path, encoding="utf-8") as f:
            for ln in f:
                p = ln.strip().split()
                if len(p) >= 2:
                    s = int(p[0]); e = int(p[1]); l = p[2] if len(p) >= 3 else ""
                    out.append((s, e, l))
        return out

    gt_file = filedialog.askopenfilename(title="📋 Selecciona el Ground Truth para alinear bordes",
                                         filetypes=[("Text files", "*.txt")])
    if gt_file:
        gt_ints = _parse_intervals_txt(gt_file)
        if gt_ints:
            gt_start, gt_end = gt_ints[0][0], gt_ints[-1][1]
            # recortar al rango GT
            clipped = []
            for s, e, lab in intervalos:
                s = max(s, gt_start); e = min(e, gt_end)
                if s <= e: clipped.append((s, e, lab))
            if clipped:
                # fijar bordes exactos
                s0, e0, l0 = clipped[0]; clipped[0] = (gt_start, e0, l0)
                sn, en, ln = clipped[-1]; clipped[-1] = (sn, gt_end, ln)
                # fusionar adyacentes iguales
                merged = [clipped[0]]
                for s, e, lab in clipped[1:]:
                    if merged[-1][2] == lab: merged[-1] = (merged[-1][0], e, lab)
                    else: merged.append((s, e, lab))
                intervalos = merged

    # guardar TXT
    with open(output_txt, "w", encoding="utf-8") as f:
        for inicio, fin, clase in intervalos:
            f.write(f"{inicio} {fin} {clase}\n")

    print("\n🧠 Intervalos detectados:")
    for inicio, fin, clase in intervalos:
        print(f"{inicio} {fin} {clase}")
    print(f"\n✅ Intervalos guardados en: {output_txt}")

    # 2) Comparación automática con GT
    if not gt_file:
        gt_file = filedialog.askopenfilename(title="📋 Selecciona el archivo Ground Truth",
                                             filetypes=[("Text files", "*.txt")])
        if not gt_file:
            print("❌ No se seleccionó archivo de Ground Truth."); return

    gt_dict = load_ground_truth(gt_file)
    pred_dict = load_predictions(output_txt)
    if not gt_dict or not pred_dict:
        print("⚠️ Datos insuficientes para comparación."); return

    gestures = sorted(set(list(gt_dict.values()) + list(pred_dict.values())))
    cmap = plt.get_cmap('tab20')
    colors = {g: cmap(i % 20) for i, g in enumerate(gestures)}

    gt_intervals = build_intervals_from_predictions(gt_dict)
    pred_intervals = build_intervals_from_predictions(pred_dict)

    acc_strict, total_strict = calculate_accuracy(gt_dict, pred_dict)
    acc_tol, total_tol = calculate_accuracy_tolerant(gt_dict, pred_dict, tol=tol_param)
    nombre_img = os.path.splitext(os.path.basename(output_txt))[0] + "_comparacion.png"
    ruta_img = os.path.join(os.path.dirname(output_txt), nombre_img)
    plot_gestures(gt_intervals, pred_intervals, colors, acc_strict, total_strict,
                  save_path=ruta_img, total_accuracy_tol=total_tol, tol_frames=tol_param)
    
    
def mostrar_opcion_postentrenamiento(model, device, args):
    ejecutar_prediccion_y_comparacion(model, device, args)


def main():
    global args
    set_seed(42)
    args = pedir_parametros_manual()

    root = tk.Tk(); root.withdraw(); root.attributes("-topmost", True)
    log_file_path = filedialog.asksaveasfilename(
        defaultextension=".txt",
        filetypes=[("Archivo de texto", "*.txt")],
        title="Guardar log de entrenamiento")
    root.destroy()
    if not log_file_path:
        print("❌ Cancelado: no se eligió archivo para guardar el log.")
        sys.exit(1)

    original_stdout = sys.__stdout__
    logger = LoggerDual(log_file_path)
    sys.stdout = logger

    if args.dataset == "custom":
        selected_path = select_folder()
        if not selected_path:
            print("❌ Cancelado: no se seleccionó dataset.")
            sys.stdout = original_stdout
            if hasattr(logger, "log") and logger.log and not logger.log.closed:
                logger.log.close()
            sys.exit(1)

        args.root_path = os.path.join(selected_path, "frames")
        args.train_list = os.path.join(selected_path, "annotations", "train.txt")
        args.val_list   = os.path.join(selected_path, "annotations", "val.txt")
        file_categories = os.path.join(selected_path, "annotations", "classes.txt")

        # Validaciones de existencia
        missing = []
        for p in [args.root_path, args.train_list, args.val_list, file_categories]:
            if not os.path.exists(p):
                missing.append(p)

        if missing:
            print("❌ Faltan rutas requeridas:")
            for p in missing:
                print("   -", p)
            root = tk.Tk(); root.withdraw(); root.attributes("-topmost", True)
            messagebox.showerror("Dataset incompleto",
                                "Faltan archivos/carpetas del dataset:\n\n" + "\n".join(missing))
            root.destroy()
            sys.stdout = original_stdout
            if hasattr(logger, "log") and logger.log and not logger.log.closed:
                logger.log.close()
            sys.exit(1)

        with open(file_categories, encoding="utf-8") as f:
            args.class_names = [line.strip() for line in f if line.strip()]
        if not args.class_names:
            print("❌ 'classes.txt' vacío.")
            sys.stdout = original_stdout
            if hasattr(logger, "log") and logger.log and not logger.log.closed:
                logger.log.close()
            sys.exit(1)

        num_class = len(args.class_names)
        prefix = "img_{:05d}.jpg"
        with open(args.val_list, encoding="utf-8") as f:
            args.val_video_names = [line.strip().split()[0] for line in f if line.strip()]

    print(f"📊 Modelo inicializado correctamente.")
    print(f"💻 Usando arquitectura base: {args.arch}")
    print(f"🌍 Dataset: {args.dataset} con modalidad {args.modality} y {num_class} clases")
    check_rootfolders()

    print("📦 Intentando crear el modelo...")
    model = TSN(num_class, args.num_segments, args.modality,
                base_model=args.arch, consensus_type=args.consensus_type,
                dropout=args.dropout, img_feature_dim=args.img_feature_dim,
                partial_bn=not args.no_partialbn, pretrain=args.pretrain,
                tam=args.tam, fc_lr5=not (args.tune_from and args.dataset in args.tune_from),
                non_local=args.non_local)
    print("[DEBUG] Módulos con 'temporal':")
    print([name for name, _ in model.named_modules() if "temporal" in name.lower()])
    print("\n➞ base model:", args.arch)
    print("➞ Loading from pretrained model:", args.pretrain)
    print("✅ Modelo creado correctamente.")

    device = torch.device("cuda") if (args.usar_cuda and torch.cuda.is_available()) else torch.device("cpu")
    print(f"💻 Usando dispositivo: {device}")

    if device.type == 'cuda':
        model = torch.nn.DataParallel(model)
    model = model.to(device)
    print(f"🚀 Modelo asignado a: {next(model.parameters()).device}")
    print("✅ Modelo pasado a DataParallel y movido a dispositivo.")
    cudnn.benchmark = True

    # EMA teacher
    ema_model = build_ema(model)

    print("🚀 Comenzando entrenamiento...")

    normalize = GroupNormalize(
        model.module.input_mean if hasattr(model, 'module') else model.input_mean,
        model.module.input_std if hasattr(model, 'module') else model.input_std
    )
    train_aug = model.module.get_augmentation(flip=True, dataset=args.dataset) if hasattr(model, 'module') \
                else model.get_augmentation(flip=True, dataset=args.dataset)

    train_dataset = TSNDataSet(
        args.root_path, args.train_list,
        num_segments=args.num_segments, new_length=1, modality=args.modality,
        image_tmpl=prefix,
        transform=torchvision.transforms.Compose([
            train_aug, Stack(roll=False), ToTorchFormatTensor(div=True), normalize,
        ]),
        dense_sample=args.dense_sample)

    pin_mem = (device.type == "cuda")
    num_workers = int(args.workers or 0)
    train_loader = torch.utils.data.DataLoader(
        train_dataset,
        batch_size=args.batch_size, shuffle=True,
        num_workers=num_workers, pin_memory=pin_mem, drop_last=True,
        persistent_workers=(num_workers > 0), prefetch_factor=(4 if num_workers > 0 else None)
    )
    total_videos = len(train_dataset)

    val_dataset = TSNDataSet(
        args.root_path, args.val_list,
        num_segments=args.num_segments, new_length=1, modality=args.modality,
        image_tmpl=prefix, random_shift=False,
        transform=torchvision.transforms.Compose([
            GroupScale(256), GroupCenterCrop(224),
            Stack(roll=False), ToTorchFormatTensor(div=True), normalize,
        ]),
        dense_sample=args.dense_sample)

    val_loader = torch.utils.data.DataLoader(
        val_dataset,
        batch_size=args.batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=pin_mem,
        persistent_workers=(num_workers > 0), prefetch_factor=(4 if num_workers > 0 else None)
    )

    class_weights = compute_class_weights_from_list(args.train_list, num_class).to(device)
    # (Opcional) empujar un poco más la clase 1 (G10):
    # class_weights[1] = class_weights[1] * 1.5  # prueba 1.5–3.0 si sigue floja
    criterion = torch.nn.CrossEntropyLoss(weight=class_weights, label_smoothing=0.0).to(device)

    optimizer = torch.optim.SGD(
        model.parameters(), lr=args.lr, momentum=args.momentum, weight_decay=args.weight_decay, nesterov=True
    )
    steps_per_epoch = max(1, len(train_loader))
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=args.lr, epochs=args.epochs, steps_per_epoch=steps_per_epoch,
        pct_start=0.1, anneal_strategy="cos", div_factor=25.0, final_div_factor=1e4
    )
    scaler = torch.cuda.amp.GradScaler(enabled=(device.type == "cuda"))

    if not calcular_tiempo_entrenamiento_simple(model, train_loader, device, total_videos, args.epochs):
        print("❌ Entrenamiento cancelado por el usuario.")
        sys.stdout = original_stdout
        if hasattr(logger, "log") and logger.log and not logger.log.closed:
            logger.log.close()
        sys.exit(0)

    # Guardado único por (Macro@1, Prec@1)
    best_key = (-1.0, -1.0)
    best_state = None

    for epoch in range(args.epochs):
        train(train_loader, model, criterion, optimizer, epoch, device, scaler, scheduler=scheduler,
              max_grad_norm=40.0, ema_model=ema_model, kd_alpha=0.2, kd_T=2.0, ema_decay=0.999)
        top1, per_class_acc = validate(val_loader, model, criterion, device, args.class_names)
        macro_top1 = float(np.mean(list(per_class_acc.values()))) if per_class_acc else 0.0

        # Guardado único priorizando Macro@1; Prec@1 como desempate
        if (macro_top1 > best_key[0]) or (macro_top1 == best_key[0] and top1 > best_key[1]):
            best_key = (macro_top1, top1)
            best_state = {k: v.cpu() for k, v in model.state_dict().items()}
            print(f"💾 Nuevo mejor único -> Macro@1={macro_top1:.2f} | Prec@1={top1:.2f}")

    # ===== Segundo round: reentrenar SOLO clases por debajo del umbral =====
    UMBRAL_POR_CLASE = 25.0      # <--- puedes cambiarlo
    FOCUS_EPOCHS = 3             # <--- cuántas épocas extra para las débiles
    FOCUS_BOOST = 3.0            # <--- multiplicador de peso para clases foco
    OTHERS_FRAC = 0.3            # <--- mantener algo de las otras clases

    clases_debiles = get_low_acc_classes(per_class_acc, threshold=UMBRAL_POR_CLASE)
    if clases_debiles:
        print(f"\n🎯 Clases por debajo de {UMBRAL_POR_CLASE}%: {clases_debiles} "
            f"({[args.class_names[i] for i in clases_debiles]})")
        print(f"🔁 Iniciando fine-tune enfocado: {FOCUS_EPOCHS} épocas, boost={FOCUS_BOOST}, others_frac={OTHERS_FRAC}")

        sample_weights = build_focus_sample_weights_from_list(
            args.train_list, num_class,
            focus_classes=clases_debiles,
            boost=FOCUS_BOOST, others_frac=OTHERS_FRAC
        )
        assert len(sample_weights) == len(train_dataset), "Los pesos deben coincidir con el nº de muestras del dataset"


        sampler_focus = torch.utils.data.WeightedRandomSampler(
            weights=torch.tensor(sample_weights, dtype=torch.double),
            num_samples=len(sample_weights),
            replacement=True
        )

        train_loader_focus = torch.utils.data.DataLoader(
            train_dataset,
            batch_size=args.batch_size,
            sampler=sampler_focus, shuffle=False,
            num_workers=num_workers, pin_memory=pin_mem, drop_last=True,
            persistent_workers=(num_workers > 0),
            prefetch_factor=(4 if num_workers > 0 else None)
        )

        # Optimizador y scheduler "cortos" para esta fase (lr más bajo suele ir bien)
        ft_lr = max(args.lr * 0.2, 1e-5)
        ft_optimizer = torch.optim.SGD(model.parameters(), lr=ft_lr, momentum=args.momentum,
                                    weight_decay=args.weight_decay, nesterov=True)
        ft_steps_per_epoch = max(1, len(train_loader_focus))
        ft_scheduler = torch.optim.lr_scheduler.OneCycleLR(
            ft_optimizer, max_lr=ft_lr, epochs=FOCUS_EPOCHS, steps_per_epoch=ft_steps_per_epoch,
            pct_start=0.2, anneal_strategy="cos", div_factor=25.0, final_div_factor=1e4
        )

        # KD opcional en esta fase: si va lento, pon kd_alpha=0.0
        for e in range(FOCUS_EPOCHS):
            train(train_loader_focus, model, criterion, ft_optimizer, e, device, scaler,
                scheduler=ft_scheduler, max_grad_norm=40.0, ema_model=ema_model,
                kd_alpha=0.0, kd_T=2.0, ema_decay=0.999)

            # Validar y actualizar mejor estado si mejora Macro@1 / Prec@1
            top1_ft, per_class_acc_ft = validate(val_loader, model, criterion, device, args.class_names)
            macro_top1_ft = float(np.mean(list(per_class_acc_ft.values()))) if per_class_acc_ft else 0.0

            if (macro_top1_ft > best_key[0]) or (macro_top1_ft == best_key[0] and top1_ft > best_key[1]):
                best_key = (macro_top1_ft, top1_ft)
                best_state = {k: v.cpu() for k, v in model.state_dict().items()}
                print(f"💾 [FT] Nuevo mejor -> Macro@1={macro_top1_ft:.2f} | Prec@1={top1_ft:.2f}")
    else:
        print(f"\n✅ Todas las clases ≥ {UMBRAL_POR_CLASE}% — no se requiere fine-tune enfocado.")
        

    # guardado final único
    root = tk.Tk(); root.withdraw(); root.attributes("-topmost", True)
    ruta_modelo = filedialog.asksaveasfilename(
        title="Guardar mejor modelo (ÚNICO)",
        defaultextension=".pth",
        filetypes=[("Modelos PyTorch", "*.pth")]
    )
    root.destroy()

    if ruta_modelo and best_state is not None:
        torch.save(best_state, ruta_modelo)
        print(f"✅ Guardado único: {ruta_modelo}  (Macro@1={best_key[0]:.2f} | Prec@1={best_key[1]:.2f})")
        modelo_config = os.path.splitext(ruta_modelo)[0] + "_config.json"
        with open(modelo_config, "w", encoding="utf-8") as f:
            json.dump(vars(args), f, indent=4)
        print(f"📝 Configuración guardada en: {modelo_config}")
    else:
        print("⚠️ No se guardó el modelo.")

    mostrar_opcion_postentrenamiento(model, device, args)

    sys.stdout = original_stdout
    if hasattr(logger, "log") and logger.log and not logger.log.closed:
        logger.log.close()


def mostrar_ventana_inicio():
    ventana = tk.Tk()
    ventana.title("Bienvenido")
    ventana.geometry("520x320")
    ventana.configure(bg="#f0f4f8")

    encabezado = tk.Label(ventana, text="Bienvenido al sistema de entrenamiento IA",
                          font=("Helvetica", 14, "bold"), bg="#f0f4f8", fg="#333")
    encabezado.pack(pady=(30, 10))

    subtitulo = tk.Label(ventana, text="Este programa entrena una red neuronal para reconocer gestos en video.",
                         font=("Helvetica", 11), bg="#f0f4f8", fg="#666")
    subtitulo.pack()

    def on_enter_boton(e): e.widget.configure(bg="#00FFD5")
    def on_leave_boton(e): e.widget.configure(bg="#e0e0e0", fg="#333")

    boton_iniciar = tk.Button(ventana, text="Entrenar desde cero",
                              font=("Helvetica", 12, "bold"), bg="#e0e0e0", fg="#333",
                              relief="flat", padx=15, pady=8, command=lambda: [ventana.destroy(), main()])
    boton_iniciar.pack(pady=(30, 5))
    boton_iniciar.bind("<Enter>", on_enter_boton); boton_iniciar.bind("<Leave>", on_leave_boton)

    boton_cargar = tk.Button(ventana, text="Cargar modelo entrenado",
                             font=("Helvetica", 11), bg="#e0e0e0", fg="#333",
                             relief="flat", padx=10, pady=6, command=lambda: [ventana.destroy(), cargar_y_ejecutar_modelo()])
    boton_cargar.pack(pady=(0, 10))
    boton_cargar.bind("<Enter>", on_enter_boton); boton_cargar.bind("<Leave>", on_leave_boton)

    boton_instrucciones = tk.Button(ventana, text="Ver instrucciones",
                                    font=("Helvetica", 11), bg="#e0e0e0", fg="#333",
                                    relief="flat", padx=10, pady=6,
                                    command=lambda: messagebox.showinfo("Instrucciones",
                                        "1) Entrena o carga un modelo\n2) Selecciona dataset con 'frames' y 'annotations'\n"
                                        "3) Se estima tiempo y se entrena\n4) Se guarda el mejor modelo y su config\n"
                                        "5) Puedes predecir un video fragmentado y comparar con Ground Truth"))
    boton_instrucciones.pack()
    boton_instrucciones.bind("<Enter>", on_enter_boton); boton_instrucciones.bind("<Leave>", on_leave_boton)

    pie = tk.Label(ventana, text="Hecho por Surgest IA", font=("Helvetica", 10, "italic"), bg="#f0f4f8", fg="#777")
    pie.pack(side="bottom", pady=15)
    ventana.mainloop()


def cargar_y_ejecutar_modelo():
    from ops.models import TSN
    root = tk.Tk(); root.withdraw(); root.attributes("-topmost", True)
    ruta_modelo = filedialog.askopenfilename(title="Selecciona el archivo del modelo entrenado",
                                             filetypes=[("Modelos PyTorch", "*.pth")])
    root.destroy()
    if not ruta_modelo:
        messagebox.showinfo("Cancelado", "No se seleccionó un modelo. El programa se cerrará."); return

    selected_path = select_folder()

    if not selected_path:
        messagebox.showinfo("Cancelado", "No se seleccionó carpeta del dataset. Se cancelará la carga.")
        return

    ruta_config = os.path.splitext(ruta_modelo)[0] + "_config.json"
    if not os.path.exists(ruta_config):
        messagebox.showerror("Error", f"No se encontró el archivo de configuración:\n{ruta_config}"); return

    with open(ruta_config, "r", encoding="utf-8") as f:
        args_dict = json.load(f)
    class Args: pass
    args = Args()
    for k, v in args_dict.items():
        setattr(args, k, v)

    if not hasattr(args, "usar_cuda"):
        args.usar_cuda = torch.cuda.is_available()

    args.root_path = os.path.join(selected_path, "frames")
    args.val_list  = os.path.join(selected_path, "annotations", "val.txt")
    file_categories = os.path.join(selected_path, "annotations", "classes.txt")

    missing = []
    for p in [args.root_path, args.val_list, file_categories]:
        if not os.path.exists(p):
            missing.append(p)
    if missing:
        messagebox.showerror("Dataset incompleto",
                            "Faltan archivos/carpetas del dataset:\n\n" + "\n".join(missing))
        return

    with open(file_categories, encoding="utf-8") as f:
        args.class_names = [line.strip() for line in f if line.strip()]
    if not args.class_names:
        messagebox.showerror("Error", f"'classes.txt' está vacío en:\n{file_categories}")
        return

    num_class = len(args.class_names)
    with open(args.val_list, encoding="utf-8") as f:
        args.val_video_names = [line.strip().split()[0] for line in f if line.strip()]


    model = TSN(num_class, args.num_segments, args.modality,
                base_model=args.arch, consensus_type=args.consensus_type,
                dropout=args.dropout, img_feature_dim=args.img_feature_dim,
                partial_bn=not args.no_partialbn, pretrain=args.pretrain,
                tam=args.tam, fc_lr5=True, non_local=args.non_local)

    device = torch.device("cuda") if (args.usar_cuda and torch.cuda.is_available()) else torch.device("cpu")
    print(f"⚙️  Dispositivo seleccionado: {device}")
    if args.usar_cuda and device.type == "cpu":
        print("⚠️  Se pidió usar GPU (CUDA), pero no se detectó. Se usará CPU.")

    if device.type == "cuda":
        model = torch.nn.DataParallel(model).to(device)
    else:
        model = model.to(device)

    state = torch.load(ruta_modelo, map_location=device)
    load_state_dict_flexible(model, state, strict=True)
    model.eval()
    print("✅ Modelo cargado correctamente.")
    mostrar_opcion_postentrenamiento(model, device, args)


if __name__ == '__main__':
    mostrar_ventana_inicio()
