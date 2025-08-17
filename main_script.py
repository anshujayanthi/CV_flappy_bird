import neat.config
import neat.population
import pygame
import neat
import os
import random
import cv2 as cv
pygame.font.init()



SCREEN_WIDTH = 550
SCREEN_HEIGHT = 800


BIRD_IMGS = [
	pygame.transform.scale2x(pygame.image.load(os.path.join("imgs","bird1.png"))),
	pygame.transform.scale2x(pygame.image.load(os.path.join("imgs","bird2.png"))),
	pygame.transform.scale2x(pygame.image.load(os.path.join("imgs","bird3.png"))),
]

PIPE_IMG = pygame.transform.scale2x(pygame.image.load(os.path.join("imgs","pipe.png")))

BASE_IMG = pygame.transform.scale2x(pygame.image.load(os.path.join("imgs","base.png")))

BACKGROUND_IMG = pygame.transform.scale2x(pygame.image.load(os.path.join("imgs","bg.png")))

SCORE_FONT = pygame.font.SysFont("comicsans",50)


# TO DO : Add bird rotation and animations


def capture_frame_and_display():
    print("Reached here!")
    screen = pygame.display.get_surface()
    capture = pygame.surfarray.pixels3d(screen)
    capture = capture.transpose([1, 0, 2])
    capture_bgr = cv.cvtColor(capture, cv.COLOR_RGB2BGR)
    #capture_bgr = cv.cvtColor(capture, cv.COLOR_RGB2GRAY)
    canny = cv.Canny(capture_bgr,125,175)
    cv.imshow("game screen",canny)
    contours, hiearchies = cv.findContours(canny,cv.RETR_LIST,cv.CHAIN_APPROX_SIMPLE)
    print(f"The size of contours is {len(contours)}!")
     



class Bird:

	def __init__(self,x,y):
		self.x = x 
		self.y = y 
		self.tick_count = 0
		self.velocity = 0
		self.img = BIRD_IMGS[0]

	def jump(self):
		self.tick_count = 0
		self.velocity = -10.5

	def move(self):
		self.tick_count += 1
		displacement = (self.velocity)*(self.tick_count) + 1.5*(self.tick_count**2)

		if displacement > 16: # terminal velocity
			displacement = 16

		if displacement < 0:
			displacement -= 2

		self.y += displacement

	def draw(self,window):
		bird_rect = (self.img).get_rect(center = (self.x,self.y))
		window.blit(self.img,bird_rect)

	def get_mask(self):
		return pygame.mask.from_surface(self.img)

class Base:
	velocity = 5
	img = BASE_IMG
	
	def __init__(self,y):
		self.y = y
		self.img_width = self.img.get_width()
		self.x1 = 0
		self.x2 = self.img_width

	def move(self):
		self.x1 -= self.velocity
		self.x2 -= self.velocity

		if self.x1 + self.img_width < 0:
			self.x1 = self.x2 + self.img_width

		if self.x2 + self.img_width < 0:
			self.x2 = self.x1 + self.img_width

	def draw(self,window):
		base_rect_1 = (self.img).get_rect(topleft = (self.x1,self.y))
		base_rect_2 = (self.img).get_rect(topleft = (self.x2,self.y))
		window.blit(self.img,base_rect_1)
		window.blit(self.img,base_rect_2)

class Pipe:
	velocity = 5
	gap = 200
	passed = False

	def __init__(self,x):

		self.x = x 
		self.bottom_img = PIPE_IMG
		self.top_img = pygame.transform.flip(PIPE_IMG,False,True)

		self.top = 0
		self.bottom = 0
		self.height = 0

		self.set_top_bottom()
	
	def set_top_bottom(self):
		self.height = random.randrange(50,450)
		self.top = self.height -  self.top_img.get_height()
		self.bottom = self.height + self.gap

	def move(self):
		self.x -= self.velocity

	def draw(self,window):
		top_pipe_rect = (self.top_img).get_rect(topleft = (self.x,self.top))
		bottom_pipe_rect = (self.top_img).get_rect(topleft = (self.x,self.bottom))
		window.blit(self.top_img,top_pipe_rect)
		window.blit(self.bottom_img,bottom_pipe_rect)

	def collide(self,bird):
		bird_mask = bird.get_mask()
		top_mask = pygame.mask.from_surface(self.top_img)
		bottom_mask = pygame.mask.from_surface(self.bottom_img)

		top_offset = (self.x - bird.x, self.top - round(bird.y))
		bottom_offset = (self.x - bird.x, self.bottom - round(bird.y))

		bottom_collision_point = bird_mask.overlap(bottom_mask,bottom_offset)
		top_collision_point = bird_mask.overlap(top_mask,top_offset)

		return bottom_collision_point != None or top_collision_point != None


def draw_window(window,birds,base,pipes,score):
	window.blit(BACKGROUND_IMG,(0,0))

	for bird in birds:
		bird.draw(window)

	base.draw(window)

	for pipe in pipes:
		pipe.draw(window)

	text = SCORE_FONT.render(f"Score : {score}",1,(255,255,255))
	window.blit(text,(SCREEN_WIDTH - 10 - text.get_width(),10))

	pygame.display.update()


def fitness(genomes,config):
	birds = []
	nets = []
	ge = []
	base = Base(750)
	pipes = [Pipe(700)]
	window = pygame.display.set_mode((SCREEN_WIDTH,SCREEN_HEIGHT))
	clock = pygame.time.Clock()
	score = 0

	game_over = False

	for _,genome in genomes:
		neural_network = neat.nn.FeedForwardNetwork.create(genome,config)
		nets.append(neural_network)
		birds.append(Bird(230,350))
		genome.fitness = 0
		ge.append(genome)

	while not game_over:
		clock.tick(40)
		for event in pygame.event.get():

			if event.type == pygame.QUIT:
				game_over = True
				pygame.quit()
				quit()
			
			elif event.type == pygame.KEYDOWN:

				if event.key == pygame.K_SPACE:
					bird.jump()
				if event.key == pygame.K_c:
					game_over = True
				if event.key == pygame.K_s:
					capture_frame_and_display()


		draw_window(window,birds,base,pipes,score)
		
		base.move()

		pipe_idx = 0
		if len(birds) > 0:
			if len(pipes) > 1 and birds[0].x > pipes[0].x + pipes[0].top_img.get_width():
				pipe_idx = 1
		else:
			break
		
		for idx,bird in enumerate(birds):
			bird.move()
			should_jump = nets[idx].activate((bird.y,abs(bird.y - pipes[pipe_idx].height),abs(bird.y - pipes[pipe_idx].bottom)))
			if should_jump[0] > 0.5:
				bird.jump()

		rem = []
		for pipe in pipes:
			pipe.move()
			for idx,bird in enumerate(birds):
				if pipe.collide(bird):
					# should we -1 from fitness?
					ge.pop(idx)
					nets.pop(idx)
					birds.pop(idx)
				if pipe.passed == False and pipe.x + pipe.top_img.get_width() <= bird.x:
					score += 1
					pipe.passed = True
					pipes.append(Pipe(550))

			
			if pipe.x + pipe.top_img.get_width() < 0:
				rem.append(pipe)

		for pipe in rem:
			pipes.remove(pipe)

		rem_indices = []
		for idx,bird in enumerate(birds):
			if bird.y + bird.img.get_width() >= 750 or bird.y < 0:
				# should we -1 from fitness?
				ge.pop(idx)
				nets.pop(idx)
				birds.pop(idx)
			else:
				ge[idx].fitness += 0.1
				





def run(config_file_path):
	config = neat.config.Config(neat.DefaultGenome,neat.DefaultReproduction,neat.DefaultSpeciesSet,neat.DefaultStagnation,config_file_path)

	population = neat.Population(config)
	population.add_reporter(neat.StdOutReporter(True))
	population.add_reporter(neat.StatisticsReporter())

	winner = population.run(fitness,50)


if __name__ == "__main__":
	local_dir = os.path.dirname("__file__")
	config_file_path = os.path.join(local_dir,"config-file.txt")
	run(config_file_path)
