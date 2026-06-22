
# How to use the code

_!!! Please change the 'json_path' at bottom of code. _


Method:
1. create map (): 
   expand_char_map: map with a expansion of 'W' 
   expand_nummer_map : expand_nummer_map with 'P'=4 ‘B’=1 ‘M’=1 ‘W’ = 0
2. search a best time map of all postions.
   make echo probablity map.
   best_time_map: shortest time of all postions back to Cave (BF search)
3. make actions plan depends on the maps.
   greedy search with Penalty.

************************************************************************************************************************************************

# Repository for ss24.2.0.a/ji18faba-2
This is the repository for you solution. You can modify this README file any way you see fit.

**Topic:** SS24 Assignment 2.0.A (Warm-up): Find the Wumpus Cave

**Early deadline:** 2024-05-02 *(make an early submission until this date that would get you at least 1 point for the solution (not the README/explanation). Otherwise we might think that you are not interested in the project and give your spot to someone of the waiting list.)*

**If you don't know git:** You might be interested in [this note](https://gitlab.rrze.fau.de/wrv/AISysProj/admin/general/-/blob/main/git-intro.md?ref_type=heads), which introduces git and links to a video with a hands-on introduction specific for AISysProj.




************************************************************************************************************************************************
02.05.2024
Shi Yan. ji18faba, 23062937, No partner

my solution idea:
1. create map (): 
   expand_char_map: map with a expansion of 'W'
   expand_nummer_map : expand_nummer_map with 'P'=4 ‘B’=1 ‘M’=1 ‘W’ = 0
2. search a best time map of all postions.
   make echo probablity map.
   best_time_map: shortest time of all postions back to Cave 
3. make actions plan depends on the maps.

sorry for saying not a lot! And i have some problem: 

Problem 1:
x and y and direction Obfuscation, because of this i can't set a right recursion boundary. 
 For example, when i get a string map like this: PPP /n CCC /n MMM
 Map in _python array_ looks like as follow. Is right?   

            x 0->3
           y   PPP        
           |   CCC        
           3   MMM 
           
 P is in the north of C, do i understand right? 

Problem 2:
I don't totally understand the Assignment details, i will tell what i understand, if there are any wrong point. Please tell me:
(1) Agent only get a value "json".
(2) Oberservation of the same json file is same. it leads to same actions and times result. For example, json file contains Map(code A), Oberservation = 'B','echo = True',no matter how many times it was tested, i will get a same result.
(3) Agent can only get Oberservation of start_position, when Agent move to second_position by probablity map, Agent get no new Oberservation.

If these two problem is solved, i think i can finish Assignment2.0 in no more than two days. Thank you for your help and understanding!

************************************************************************************************************************************************
************************************************************************************************************************************************









