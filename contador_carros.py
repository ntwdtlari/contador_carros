import cv2
import numpy as np

# Classe para gerenciar a detecção e contagem de carros
class CarCounter:
    def __init__(self, video_source=0, line_position=0.6):
        """
        Inicializa o contador de carros
        
        Args:
            video_source: 0 para webcam ou caminho do vídeo
            line_position: Posição da linha de contagem (0 a 1, onde 0 é topo e 1 é base)
        """
        self.video = cv2.VideoCapture(video_source)
        self.line_position = line_position
        self.car_count = 0
        self.cars_tracking = {}  # Dicionário para rastrear carros (chave: id, valor: info)
        self.next_car_id = 0
        
        # Parâmetros para detecção de movimento
        self.bg_subtractor = cv2.createBackgroundSubtractorMOG2(
            history=500, 
            varThreshold=36, 
            detectShadows=True
        )
        
        # Kernel para operações morfológicas
        self.kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
        
        # Área mínima para considerar como carro (evita falsos positivos)
        self.min_area = 3000
        
        print("Contador de Carros Inicializado!")
        print(f"Linha de contagem na posição: {line_position * 100}% da tela")
        
    def detect_cars(self, frame):
        """
        Detecta carros no frame usando subtração de fundo
        """
        # Aplica subtração de fundo
        fg_mask = self.bg_subtractor.apply(frame)
        
        # Remove sombras (valores de cinza médio)
        ret, fg_mask = cv2.threshold(fg_mask, 200, 255, cv2.THRESH_BINARY)
        
        # Operações morfológicas para reduzir ruído
        fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_OPEN, self.kernel)
        fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_CLOSE, self.kernel)
        
        # Encontra contornos
        contours, _ = cv2.findContours(
            fg_mask, 
            cv2.RETR_EXTERNAL, 
            cv2.CHAIN_APPROX_SIMPLE
        )
        
        car_positions = []
        h, w = frame.shape[:2]
        line_y = int(h * self.line_position)
        
        for contour in contours:
            area = cv2.contourArea(contour)
            
            # Filtra por área para considerar apenas carros
            if area > self.min_area:
                # Obtém bounding box
                x, y, box_w, box_h = cv2.boundingRect(contour)
                
                # Calcula centro do objeto
                center_x = x + box_w // 2
                center_y = y + box_h // 2
                
                car_positions.append({
                    'id': None,
                    'center': (center_x, center_y),
                    'bbox': (x, y, box_w, box_h),
                    'bottom': y + box_h,
                    'crossed': False
                })
                
                # Desenha bounding box
                cv2.rectangle(frame, (x, y), (x + box_w, y + box_h), (0, 255, 0), 2)
                cv2.circle(frame, (center_x, center_y), 5, (0, 0, 255), -1)
                
                # Mostra área
                cv2.putText(frame, f'Area: {int(area)}', 
                          (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 
                          0.5, (255, 255, 255), 2)
        
        return car_positions, line_y
    
    def update_car_count(self, car_positions, line_y):
        """
        Atualiza a contagem de carros baseada na linha de detecção
        """
        matched_ids = set()
        
        # Atribui IDs a novos carros baseado na proximidade
        for car in car_positions:
            found_id = None
            min_dist = 100  # Distância máxima para considerar o mesmo carro
            
            # Procura por um carro existente próximo
            for car_id, existing_car in self.cars_tracking.items():
                if car_id in matched_ids:
                    continue
                    
                prev_center = existing_car.get('center')
                if prev_center:
                    curr_center = car['center']
                    distance = np.sqrt((curr_center[0] - prev_center[0])**2 + 
                                     (curr_center[1] - prev_center[1])**2)
                    
                    if distance < min_dist:
                        found_id = car_id
                        min_dist = distance
            
            # Se encontrou um carro existente, usa o mesmo ID
            if found_id is not None:
                car['id'] = found_id
                matched_ids.add(found_id)
            else:
                # Novo carro
                car['id'] = self.next_car_id
                self.next_car_id += 1
        
        # Verifica cruzamentos da linha
        for car in car_positions:
            car_id = car['id']
            bottom_y = car['bottom']
            
            # Verifica se o carro cruzou a linha
            if bottom_y > line_y:
                # Verifica se este carro ainda não foi contado
                if car_id in self.cars_tracking:
                    if not self.cars_tracking[car_id].get('crossed', False):
                        self.car_count += 1
                        car['crossed'] = True
                        print(f"Carro {car_id} detectado! Total: {self.car_count}")
                else:
                    # Primeira vez que vê o carro, pode já ter cruzado
                    self.car_count += 1
                    car['crossed'] = True
                    print(f"Carro {car_id} detectado! Total: {self.car_count}")
        
        # Atualiza o dicionário de tracking
        for car in car_positions:
            self.cars_tracking[car['id']] = {
                'center': car['center'],
                'bottom': car['bottom'],
                'crossed': car.get('crossed', False)
            }
        
        return car_positions
    
    def draw_line(self, frame, line_y):
        """
        Desenha a linha de contagem no frame
        """
        h, w = frame.shape[:2]
        
        # Desenha linha principal
        cv2.line(frame, (0, line_y), (w, line_y), (0, 0, 255), 3)
        
        # Adiciona texto informativo
        cv2.putText(frame, f"Contador de Carros: {self.car_count}", 
                   (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 
                   1, (0, 255, 0), 2)
        
        cv2.putText(frame, f"Area Minima: {self.min_area}", 
                   (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 
                   0.6, (255, 255, 0), 2)
        
        cv2.putText(frame, "Linha de Contagem", 
                   (w - 200, line_y - 10), cv2.FONT_HERSHEY_SIMPLEX, 
                   0.6, (0, 0, 255), 2)
        
        return frame
    
    def run(self):
        """
        Executa o loop principal do contador
        """
        print("\nInstruções:")
        print("- Aperte 'q' para sair")
        print("- Aperte 'r' para resetar contagem")
        print("- Aperte '+' ou '-' para ajustar área mínima")
        print("- Aperte 'l' para ajustar posição da linha\n")
        
        frame_count = 0
        
        while True:
            ret, frame = self.video.read()
            
            if not ret:
                print("Vídeo finalizado!")
                break
            
            # Redimensiona para facilitar processamento (opcional)
            # frame = cv2.resize(frame, (800, 600))
            
            # Espelha a imagem
            frame = cv2.flip(frame, 1)
            
            # Detecta carros
            car_positions, line_y = self.detect_cars(frame)
            
            # Atualiza contagem
            car_positions = self.update_car_count(car_positions, line_y)
            
            # Desenha informações no frame
            frame = self.draw_line(frame, line_y)
            
            # Mostra o resultado
            cv2.imshow("Contador de Carros - Visao Computacional", frame)
            
            # Controle do teclado
            key = cv2.waitKey(1) & 0xFF
            
            if key == ord('q'):
                print("\nEncerrando contador de carros...")
                break
            elif key == ord('r'):
                self.car_count = 0
                self.cars_tracking.clear()
                self.next_car_id = 0
                print("\nContagem resetada!")
            elif key == ord('+'):
                self.min_area += 500
                print(f"Área mínima aumentada para: {self.min_area}")
            elif key == ord('-'):
                if self.min_area > 500:
                    self.min_area -= 500
                    print(f"Área mínima reduzida para: {self.min_area}")
            elif key == ord('l'):
                new_pos = float(input(f"Digite nova posição da linha (0-1, atual: {self.line_position}): "))
                if 0 <= new_pos <= 1:
                    self.line_position = new_pos
                    print(f"Linha ajustada para: {new_pos * 100}%")
                else:
                    print("Posição inválida! Use valores entre 0 e 1")
            
            frame_count += 1
        
        # Limpeza
        self.video.release()
        cv2.destroyAllWindows()
        
        print(f"\nTotal final de carros contados: {self.car_count}")

# Função principal
def main():
    print("=" * 50)
    print("SISTEMA DE CONTAGEM DE CARROS")
    print("=" * 50)
    print("\nEscolha uma opção:")
    print("1 - Usar webcam")
    print("2 - Usar arquivo de vídeo")
    
    choice = input("\nOpção (1/2): ")
    
    if choice == '1':
        counter = CarCounter(video_source=0, line_position=0.6)
        counter.run()
    elif choice == '2':
        video_path = input("Caminho do vídeo (ex: video.mp4): ")
        try:
            counter = CarCounter(video_source=video_path, line_position=0.6)
            counter.run()
        except Exception as e:
            print(f"Erro ao carregar vídeo: {e}")
    else:
        print("Opção inválida!")

if __name__ == "__main__":
    main()