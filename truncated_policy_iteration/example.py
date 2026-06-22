"""
    To use this implementation, you simply have to implement `agent_function` such that it returns a legal action.
    You can then let your agent compete on the server by calling
        python3 example.py path/to/your/config.json
    
    You can interrupt the script at any time.
    The server will remember the actions you have sent.

    Note:
        By default the client bundles multiple requests for efficiency.
        This can complicate debugging.
        You can disable it by setting `parallel_runs=False` in the last line.
"""
from truncated_policy_iteration import TruncatedPolicyIteration
from TruncatedPolicyIteration import TruncatedPolicyIteration3
import random
from tools import is_same_request_info

first=True
data = None
last_info = None

def agent_function(request_data, request_info, kill_process=False,debug=False):
    global data

    if kill_process:
        return random.choice(['SOUTH','NORTH','EAST','WEST','EXIT','FIGHT'])

    if data is None or getattr(request_info, 'action_number', 0) == 0:


        data = TruncatedPolicyIteration3(request_data)

        # if debug == True:
        #     data.first = False
        #     #data.first_action = False

    r = data.step(request_data)

    return r


# def agent_function(request_data, request_info,kill_process=True):
#     # TODO: Implement this function in a better way.
#     # The request_data contains all the relevant information (map, history, ...).
#
#     if kill_process:
#         my_list = ['SOUTH', 'NORTH', 'EAST', 'WEST','EXIT','FIGHT']  # 你的 4 个值
#         picked = random.choice(my_list)  # 随机挑选
#         return picked
#
#     print()
#
#     global data,first,last_info
#
#     if last_info != request_info:
#
#         n = last_info # 这是为了debug
#
#         last_info = request_info
#         first = True
#
#     if first == True:
#         data = TruncatedPolicyIteration3(request_data)
#         r = data.step()
#         first=False
#         return r
#     else:
#
#         r = data.step(request_data)
#         #my_list = ['SOUTH', 'NORTH', 'EAST', 'WEST','EXIT']
#
#         if r == 'EXIT':
#             first=True
#
#         return r




    # You can ignore request_info.


    # 下面这是可以运行的，使用truncated跑bridge就行

    # if kill_process:
    #     my_list = ['SOUTH', 'NORTH', 'EAST', 'WEST']  # 你的 4 个值
    #     picked = random.choice(my_list)  # 随机挑选
    #     return picked
    #
    # global data
    #
    # if getattr(request_info, 'action_number', 0) == 0:
    #     data = None
    #
    # if data is None:
    #     data = TruncatedPolicyIteration(request_data)
    #     return data.step()
    # else:
    #     return data.step(request_data)

    # global first, data
    #
    #
    #
    # if first == True:
    #
    #     data = TruncatedPolicyIteration(request_data)
    #     r = data.step()
    #     first=False
    #     return r
    # else:
    #
    #     r = data.step(request_data)
    #
    #     if r == 'EXIT':
    #         first=True
    #
    #     return r



    #
    # print('I got the following request:')
    # print(request_data)
    # if not 'skill-points' in request_data:
    #     # allocate all skill points to agility
    #     return {'agility': request_data['free-skill-points'], 'fighting': 0}
    # else:
    #     return 'EXIT'     # a very risk-averse strategy


if __name__ == '__main__':
    import sys, logging
    from client import run

    # You can set the logging level to logging.WARNING or logging.ERROR for less output.
    logging.basicConfig(level=logging.INFO)


    config_path = 'agent-configs/ss25-quest-4.json'

    run(
        agent_config_file=config_path,
        agent=agent_function,
        parallel_runs=False,     # Set it to False for debugging.
        run_limit=50,         # Stop after 1000 runs. Set to 1 for debugging.
    )







