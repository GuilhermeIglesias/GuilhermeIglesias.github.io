import cv2
import numpy as np
import requests
import threading
import time
import scipy.optimize
from ultralytics import YOLO

URL_right = "http://192.168.137.105"
URL_left  = "http://192.168.137.245"
BASELINE  = 15.0

TEMPO_ESTAVEL = 3.0
MOVIMENTO_MAX = 40
CONF_MINIMA   = 0.5     # COCO
CONF_UVAS     = 0.45    # modelo de uvas

ROTACIONAR_ESQ = False
ROTACIONAR_DIR = False

fl       = None
tantheta = None


OBJETOS_COCO = {"apple", "bottle", "banana", "orange", "cup","person", "cell phone", "bag"}

OBJETOS_UVAS = {"grape"}

status_cam         = {"L": "aguardando...", "R": "aguardando..."}
frames_recebidos   = {"L": 0, "R": 0}
ultimo_frame_tempo = {"L": 0.0, "R": 0.0}

def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}")

log("[SISTEMA] Carregando modelo COCO (objetos gerais)...")
model_coco = YOLO("yolo12n.pt")

log("[SISTEMA] Carregando modelo de UVAS (best.pt)...")
model_uvas = YOLO(r"C:\Users\guiir\IMPORTANTES\VineEye\treinamentoUVASeEsp32\best.pt")

log(f"[SISTEMA] Classes do modelo COCO: {len(model_coco.names)} classes")
log(f"[SISTEMA] Classes do modelo UVAS: {list(model_uvas.names.values())}")

frame_left  = None
frame_right = None
lock_l = threading.Lock()
lock_r = threading.Lock()

calibrado        = False
calib_fl         = None
calib_tan        = None
objetos_estaveis = {}

def ler_stream(url, lado):
    global frame_left, frame_right
    nome       = "ESQUERDA" if lado == "L" else "DIREITA"
    rotacionar = ROTACIONAR_ESQ if lado == "L" else ROTACIONAR_DIR
    tentativa  = 0

    while True:
        tentativa += 1
        status_cam[lado] = f"conectando... (tentativa {tentativa})"
        log(f"[CAM {nome}] Tentando conectar em {url} (tentativa {tentativa})")

        try:
            r = requests.get(url + "/800x600.mjpeg", stream=True, timeout=10)
            status_cam[lado] = "conectada"
            log(f"[CAM {nome}] Conectada com sucesso!")
            buf = b""
            fc  = 0

            for chunk in r.iter_content(chunk_size=4096):
                buf += chunk
                while True:
                    a     = buf.find(b"\xff\xd8")
                    b_end = buf.find(b"\xff\xd9")
                    if a == -1 or b_end == -1 or b_end <= a:
                        break
                    jpg = buf[a:b_end+2]
                    buf = buf[b_end+2:]
                    try:
                        frame = cv2.imdecode(
                            np.frombuffer(jpg, np.uint8), cv2.IMREAD_COLOR)
                        if frame is not None:
                            if rotacionar:
                                frame = cv2.rotate(frame, cv2.ROTATE_180)
                            if lado == "L":
                                with lock_l: frame_left  = frame.copy()
                            else:
                                with lock_r: frame_right = frame.copy()
                            frames_recebidos[lado] += 1
                            ultimo_frame_tempo[lado] = time.time()
                            fc += 1
                            if fc % 100 == 0:
                                log(f"[CAM {nome}] {frames_recebidos[lado]} frames recebidos")
                    except:
                        pass

        except requests.exceptions.ConnectTimeout:
            status_cam[lado] = "timeout"
            log(f"[CAM {nome}] ERRO: Timeout - camera offline ou IP errado?")
        except requests.exceptions.ConnectionError:
            status_cam[lado] = "sem conexao"
            log(f"[CAM {nome}] ERRO: Sem conexao - verifique WiFi")
        except requests.exceptions.ReadTimeout:
            status_cam[lado] = "timeout leitura"
            log(f"[CAM {nome}] ERRO: Stream parou de responder")
        except Exception as e:
            status_cam[lado] = "erro"
            log(f"[CAM {nome}] ERRO inesperado: {e}")

        log(f"[CAM {nome}] Reconectando em 3s...")
        time.sleep(3)

t_l = threading.Thread(target=ler_stream, args=(URL_left,  "L"), daemon=True)
t_r = threading.Thread(target=ler_stream, args=(URL_right, "R"), daemon=True)
t_l.start()
t_r.start()
log("[SISTEMA] Threads iniciadas para ambas as cameras")


# DETECÇÃO 
def detectar(frame):
    boxes_todas = []
    nomes_todos = []

    #COCO
    res = model_coco(frame, conf=CONF_MINIMA, verbose=False)[0]
    if res.boxes is not None and len(res.boxes) > 0:
        xyxy = res.boxes.xyxy.cpu().numpy()
        cls  = res.boxes.cls.cpu().numpy().astype(int)
        for b, c in zip(xyxy, cls):
            nome = model_coco.names[c]
            if nome in OBJETOS_COCO:
                boxes_todas.append(b)
                nomes_todos.append(nome)

    #Modelo de UVAS
    res = model_uvas(frame, conf=CONF_UVAS, verbose=False)[0]
    if res.boxes is not None and len(res.boxes) > 0:
        xyxy = res.boxes.xyxy.cpu().numpy()
        cls  = res.boxes.cls.cpu().numpy().astype(int)
        for b, c in zip(xyxy, cls):
            nome = model_uvas.names[c]
            if nome in OBJETOS_UVAS:
                boxes_todas.append(b)
                nomes_todos.append(nome)

    if not boxes_todas:
        return np.array([]), []
    return np.array(boxes_todas), nomes_todos

def centro_x(box):
    return (box[0] + box[2]) / 2

def box_moveu(box_nova, box_antiga, limite=MOVIMENTO_MAX):
    if box_antiga is None:
        return True
    dx = abs(centro_x(box_nova) - centro_x(box_antiga))
    dy = abs((box_nova[1]+box_nova[3])/2 - (box_antiga[1]+box_antiga[3])/2)
    return dx > limite or dy > limite

def calcular_distancia(box_l, box_r, sz1):
    if calib_fl is None or calib_tan is None:
        return None
    disp = centro_x(box_l) - centro_x(box_r)
    if disp > 1:
        return (BASELINE / 2) * sz1 * (1 / calib_tan) / disp + calib_fl
    return None

def calibrar_automatico(dist_cm, boxes_l, boxes_r, sz1):
    global calibrado, calib_fl, calib_tan
    if not hasattr(calibrar_automatico, "pontos"):
        calibrar_automatico.pontos = []

    if len(boxes_l) == 0 or len(boxes_r) == 0:
        log("[CALIB] Nenhum objeto visivel para calibrar")
        return

    areas_l = [(b[2]-b[0])*(b[3]-b[1]) for b in boxes_l]
    areas_r = [(b[2]-b[0])*(b[3]-b[1]) for b in boxes_r]
    bl   = boxes_l[np.argmax(areas_l)]
    br   = boxes_r[np.argmax(areas_r)]
    disp = centro_x(bl) - centro_x(br)

    if disp <= 0:
        log(f"[CALIB] Disparidade negativa ({disp:.1f}px) - troque URL_left e URL_right!")
        return

    calibrar_automatico.pontos.append((dist_cm, disp, sz1))
    n = len(calibrar_automatico.pontos)
    log(f"[CALIB] Ponto {n}/2 guardado: {dist_cm}cm | disparidade={disp:.1f}px")

    if n >= 2:
        d1, disp1, sz = calibrar_automatico.pontos[0]
        d2, disp2, _  = calibrar_automatico.pontos[-1]

        if d1 == d2:
            log("[CALIB] ERRO: distancias iguais! Use valores diferentes.")
            calibrar_automatico.pontos.pop()
            return

        calib_fl  = d1 - disp1 * d2 / disp2
        calib_tan = (1 / (d2 - calib_fl)) * (BASELINE / 2) * sz / disp2
        calibrado = True

        est1 = (BASELINE/2)*sz*(1/calib_tan)/disp1 + calib_fl
        est2 = (BASELINE/2)*sz*(1/calib_tan)/disp2 + calib_fl

        log("=" * 50)
        log("[CALIB] CALIBRACAO CONCLUIDA!")
        log(f"[CALIB] fl       = {calib_fl:.6f}")
        log(f"[CALIB] tantheta = {calib_tan:.6f}")
        log(f"[CALIB] Verificacao: {d1}cm->{est1:.1f}cm | {d2}cm->{est2:.1f}cm")
        log("[CALIB] Cole esses valores no topo do script para nao recalibrar!")
        log("=" * 50)

def processar_e_desenhar(frame_l, frame_r):
    global objetos_estaveis

    boxes_l, nomes_l = detectar(frame_l)
    boxes_r, nomes_r = detectar(frame_r)
    sz1 = frame_r.shape[1]

    img_l = frame_l.copy()
    img_r = frame_r.copy()
    agora = time.time()

    # Log do que cada camera esta vendo (2s)
    if not hasattr(processar_e_desenhar, "ultimo_log"):
        processar_e_desenhar.ultimo_log = 0
    if agora - processar_e_desenhar.ultimo_log > 2:
        log(f"[DETECCAO] ESQ ve: {nomes_l if nomes_l else 'nada'} | "
            f"DIR ve: {nomes_r if nomes_r else 'nada'}")
        processar_e_desenhar.ultimo_log = agora

    CORES = [(255,80,80),(80,255,80),(80,80,255),
             (255,220,50),(50,220,255),(220,50,255)]

    pares = []
    if len(boxes_l) > 0 and len(boxes_r) > 0:
        n_l, n_r = len(boxes_l), len(boxes_r)
        cost = np.full((n_l, n_r), 99999.0)
        for i in range(n_l):
            for j in range(n_r):
                # comparar NOMES
                if nomes_l[i] != nomes_r[j]:
                    continue
                dy = abs((boxes_l[i][1]+boxes_l[i][3])/2 -
                         (boxes_r[j][1]+boxes_r[j][3])/2)
                dx = centro_x(boxes_l[i]) - centro_x(boxes_r[j])
                if dx < 0: dx = 10*abs(dx)
                cost[i,j] = 5*dy + dx
        tracks = scipy.optimize.linear_sum_assignment(cost)
        for i,j in zip(*tracks):
            if cost[i,j] < 99999:
                pares.append((i,j))

    for k,(i,j) in enumerate(pares):
        cor   = CORES[k % len(CORES)]
        nome  = nomes_l[i]
        box_l = boxes_l[i]
        box_r = boxes_r[j]
        chave = f"{nome}_{k}"

        if chave not in objetos_estaveis:
            objetos_estaveis[chave] = {
                "inicio": agora, "box_anterior": box_l,
                "medido": False, "distancia": None
            }
        else:
            estado = objetos_estaveis[chave]
            if box_moveu(box_l, estado["box_anterior"]):
                if estado["medido"]:
                    log(f"[DETECCAO] '{nome}' moveu-se — reiniciando contagem")
                estado.update({"inicio": agora, "medido": False, "distancia": None})
            else:
                tempo_parado = agora - estado["inicio"]
                if not estado["medido"] and tempo_parado >= TEMPO_ESTAVEL:
                    dist = calcular_distancia(box_l, box_r, sz1)
                    estado["distancia"] = dist
                    estado["medido"]    = True

                    if dist:
                        log(f"[MEDICAO] '{nome}': {dist:.1f}cm")
                    else:
                        log(f"[CALIB NECESSARIA] '{nome}' estavel! Informe a distancia real:")
                        try:
                            dist_real = float(input("  >> Distancia real em cm: "))
                            calibrar_automatico(dist_real, boxes_l, boxes_r, sz1)
                        except ValueError:
                            log("[CALIB] Valor invalido, ignorando")

            estado["box_anterior"] = box_l

        estado = objetos_estaveis[chave]
        if estado["distancia"]:
            txt = f"{nome}: {estado['distancia']:.1f}cm"
        elif not calibrado:
            tempo_parado = agora - estado["inicio"]
            restante = max(0, TEMPO_ESTAVEL - tempo_parado)
            txt = f"{nome} (calib em {restante:.0f}s)" if restante > 0 else f"{nome} (calibrando...)"
        else:
            txt = nome

        progresso = min(1.0, (agora - objetos_estaveis[chave]["inicio"]) / TEMPO_ESTAVEL)

        for img, box in [(img_l, box_l), (img_r, box_r)]:
            x1,y1,x2,y2 = box.astype(int)
            cv2.rectangle(img, (x1,y1), (x2,y2), cor, 2)
            tw = len(txt)*9
            cv2.rectangle(img, (x1,y1-22), (x1+tw,y1), cor, cv2.FILLED)
            cv2.putText(img, txt, (x1+2,y1-5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255,255,255), 1)
            bw = int((x2-x1)*progresso)
            cv2.rectangle(img, (x1,y2+2), (x1+bw,y2+7), (0,255,100), cv2.FILLED)
            cv2.rectangle(img, (x1,y2+2), (x2,y2+7), (100,100,100), 1)

    chaves_ativas = {f"{nomes_l[i]}_{k}" for k,(i,_) in enumerate(pares)}
    objetos_estaveis = {k:v for k,v in objetos_estaveis.items()
                        if k in chaves_ativas}

    if calibrado:
        cv2.putText(img_l, "CALIBRADO", (10,28),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,220,0), 2)
    else:
        pts = len(getattr(calibrar_automatico, "pontos", []))
        cv2.putText(img_l, f"SEM CALIB ({pts}/2 pontos)", (10,28),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,120,255), 2)

    # Mostrar o que cada camera detectou
    cv2.putText(img_l, f"Ve: {', '.join(nomes_l) if nomes_l else 'nada'}",
                (10, 55), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200,200,0), 1)
    cv2.putText(img_r, f"Ve: {', '.join(nomes_r) if nomes_r else 'nada'}",
                (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200,200,0), 1)

    cv2.putText(img_l, f"CAM ESQ: {status_cam['L']}",
                (10, img_l.shape[0]-10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200,200,200), 1)
    cv2.putText(img_r, f"CAM DIR: {status_cam['R']}",
                (10, img_r.shape[0]-10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200,200,200), 1)

    return img_l, img_r

log("[SISTEMA] Iniciando VineEye - Stereo ESP32-CAM + YOLO (2 modelos)")
log(f"[SISTEMA] ESQ: {URL_left}  |  DIR: {URL_right}")
log(f"[SISTEMA] Baseline: {BASELINE}cm | Tempo: {TEMPO_ESTAVEL}s | MovMax: {MOVIMENTO_MAX}px")
log(f"[SISTEMA] COCO: {', '.join(sorted(OBJETOS_COCO))}")
log(f"[SISTEMA] UVAS: {', '.join(sorted(OBJETOS_UVAS))}")
log("[SISTEMA] Aguardando cameras... Q = sair")

if fl is not None and tantheta is not None:
    calib_fl  = fl
    calib_tan = tantheta
    calibrado = True
    log(f"[SISTEMA] Calibracao pre-carregada: fl={fl} | tantheta={tantheta}")

ultimo_log_aguarda = 0

while True:
    with lock_l: fl_f = frame_left.copy()  if frame_left  is not None else None
    with lock_r: fr_f = frame_right.copy() if frame_right is not None else None

    agora = time.time()

    if fl_f is not None and fr_f is not None:
        img_l, img_r = processar_e_desenhar(fl_f, fr_f)

        img_l = cv2.resize(img_l, (640, 480))
        img_r = cv2.resize(img_r, (640, 480))
        combined = np.hstack([img_l, img_r])
        cv2.imshow("VineEye - Stereo ESP32-CAM", combined)
    else:
        if agora - ultimo_log_aguarda > 5:
            falta = []
            if fl_f is None: falta.append(f"esquerda ({status_cam['L']})")
            if fr_f is None: falta.append(f"direita ({status_cam['R']})")
            log(f"[SISTEMA] Aguardando camera(s): {', '.join(falta)}")
            ultimo_log_aguarda = agora

        espera = np.zeros((300, 800, 3), dtype=np.uint8)
        msgs = [
            "Aguardando cameras...",
            f"ESQ: {status_cam['L']}",
            f"DIR: {status_cam['R']}",
        ]
        for idx, m in enumerate(msgs):
            cor = (0,220,0) if "conectada" in m else (0,150,255)
            cv2.putText(espera, m, (30, 80+idx*60),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, cor, 2)
        cv2.imshow("VineEye - Stereo ESP32-CAM", espera)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        log("[SISTEMA] Encerrando...")
        break

cv2.destroyAllWindows()
log("[SISTEMA] Sistema encerrado.")