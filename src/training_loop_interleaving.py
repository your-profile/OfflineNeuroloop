""" 
Training Loop for Interleaving Integration 
Interleaving integration is a technique that inserts offline RL training episodes between online RL training episodes every n episodes.
This is different from the finetune integration, which is a technique that trains an agent on all of the offline data at some point in training.
"""

import numpy as np
import pandas as pd
from typing import List, Optional
from src.networks.DDPG import DDPG
from src.models.model_training import ModelTrainer
from src.networks.DQN import DQN
from src.envs.lunar_lander import LunarLander
from src.envs.flappy_bird import FlappyBirdEnv as FlappyBird
import gymnasium
import time
from tqdm import trange
from copy import deepcopy as dc
import numpy as np
import src.utils as utils
import torch
from src.neural.buffer import fNIRSBuffer
from src.rl_loop import utils_rl
from src.neural.preprocessing import DatasetProcessor
from src.seed_utils import begin_rl_training, set_global_seed

def train(env:gymnasium.Env, 
          task_df:pd.DataFrame, 
          agent: DQN, 
          clf, 
          processor: DatasetProcessor,
          ml: ModelTrainer,
          flags: list,
          fnirs_channel_names: List[str], 
          episodes_num: int, 
          steps: int, 
          window_duration_s: float, 
          granularity: str,
          means: tuple,
          fnirs_rate_hz: float = 5.2, 
          shift: float = 0.0, 
          noise = 0.0,
          smoothing_window_size: int = 0,
          eval_update: int = 200, 
          buffer_type: str = 'ER', 
          seed: int = 42,
          beta: float = 1.0,
          decoder_source: str = "fnirs",
          epsilon: float = 0.1,
          save_results: bool = False, 
          save_to_csv: bool = False,
          verbose: bool = False,
          finetune_threshold = 0.0,
          success_save_threshold = 1.0,
          save_agent = False,
          interleaving_n = 4,
          decoder_fit_reports=None,
          model_hyperparameters=None,
    ):

    start_time = time.time()

    # calculate window size + initialize buffer
    sample_period_s = 1.0 / fnirs_rate_hz
    buffer = fNIRSBuffer(window_duration_s=window_duration_s, sample_period_s=sample_period_s)
    use_online_state_dec = (0 not in flags) and utils_rl.is_state_decoder_source(decoder_source)
    step_dt_s = utils_rl.estimate_task_step_dt_s(task_df, default_dt_s=sample_period_s)
    grouped = task_df.groupby(['participantKey', 'episode'])
    
    # Calculate total number of participant episodes
    total_participant_episodes = task_df.drop_duplicates(subset=["participantKey", "episode"]).shape[0]
    print("Total Participant Episodes: ", total_participant_episodes, "Flags: ", flags)

    # domain key
    domain_key = task_df["condition"].iloc[0][0]

    online_episodes_per_participant = interleaving_n

    # granularity index
    if granularity[0] == "b": gr = 0
    if granularity[0] == "t": gr = 1
    if granularity[0] == "c": gr = 2

    # rewards, timesteps, success rate, optimality predictions
    all_average_rewards, all_total_rewards, all_episode_steps, all_episode_success, classes_truth, classes_pred = [],[],[],[],[],[]
    eval_success, combined_steps, combined_episodes = (0.0, 0, 0)

    # training progress bar
    bar_format = '{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed} < {remaining}, {rate_fmt} | {postfix}]'
    pbar = trange(episodes_num+total_participant_episodes, unit="ep", bar_format=bar_format, ascii=True)

    online_seed = begin_rl_training(seed)

    # OFFLINE DATASET PRE-TRAINING LOOP
    for (offline_episode, ((participant, episode), episode_df)) in enumerate(grouped):
        total_reward = 0
        done = False
        buffer.clear()  # smoothing must not carry classifications across episodes

        # get episode data
        rows = episode_df.reset_index(drop=True)
        n = len(rows)

        off_seed = int(rows["seed"].iloc[0])

        if domain_key == "F":
            state, _ = env.reset(seed=off_seed) #seed for flappy bird
        else:
            state = env.reset(seed=off_seed) #seed for lunar lander

        for offline_step in range(1, n):
            action = rows["actions"].iloc[offline_step]
            action_dist = rows["optimal_actions"].iloc[offline_step]
            reward_dataset = rows["rewards"].iloc[offline_step]
            state_dataset = rows["states"].iloc[offline_step]
            final_step = rows["steps"].iloc[offline_step]

            q_augmentation = 0.0

            # if action is Nan, skip
            if action != action or action_dist is None:
                action = 0
                action_dist = 0
            else:
                action = int(action)

            # take action in env
            if domain_key == "F":
                next_state, reward, done, terminated, _ = env.step(action) #flappy bird
            else:
                terminated = False
                next_state, reward, done, _ = env.step(action) #lunar lander

            fs = int(final_step) if pd.notna(final_step) else n
            if offline_step < fs - 1 and offline_step + 1 < n:
                next_action_dist = rows["optimal_actions"].iloc[offline_step + 1]
            else:
                next_action_dist = action_dist

            priority = utils_rl.td_priority(agent, "DQN", reward, action, state, next_state, done=done, buffer_type=buffer_type)

            if 0 not in flags:
                rl_timestamp = rows["time"].iloc[offline_step]
                neural_signal, clf_probs, class_truth, scoreable = utils_rl.classify_neural_at_time(
                    clf,
                    decoder_source=decoder_source,
                    rows=rows,
                    step_idx=offline_step,
                    processor=processor,
                    timestamp=rl_timestamp,
                    participant=participant,
                    window_duration_s=window_duration_s,
                    fnirs_rate_hz=fnirs_rate_hz,
                    fnirs_channels=fnirs_channel_names,
                    granularity=granularity,
                    buffer=buffer,
                    shift=shift,
                )

                if gr == 2:
                    clf_probs = "regression"

                new_neural_signal = buffer.get_neural_credit(granularity=granularity, X=smoothing_window_size)

                if noise > 0.0:
                    new_neural_signal = ml.noisy_output(clf, new_neural_signal, granularity, flip_rate=noise)

                if verbose and (1 in flags or 2 in flags or 3 in flags):
                    print(
                        f"Neuro aug flags={flags} ep={episode} pid={participant} "
                        f"signal={new_neural_signal} reward={reward}"
                    )
                reward, priority, q_augmentation = utils_rl.neuro_augment_transition(
                    reward,
                    neural_signal=new_neural_signal,
                    clf_probs=clf_probs,
                    means=means,
                    beta=beta,
                    flags=flags,
                    agent=agent,
                    algorithm="DQN",
                    action=action,
                    state=state,
                    next_state=next_state,
                    done=done,
                    buffer_type=buffer_type,
                )

                # store sample optimality prediction and truth (eval-aligned windows only)
                if scoreable and class_truth is not None:
                    if smoothing_window_size > 1 or noise > 0.0:
                        classes_pred.append(new_neural_signal)
                    else:
                        classes_pred.append(neural_signal)
                    classes_truth.append(class_truth)
                
            if domain_key == "L" and offline_step == n-1:
                reward -= 100
                # terminal shaping changes the stored reward; refresh TD (+ optional priority nudge)
                priority = utils_rl.td_priority(
                    agent, "DQN", reward, action, state, next_state,
                    done=done, buffer_type=buffer_type, q_augmentation=q_augmentation,
                )
                if 0 not in flags and 2 in flags:
                    priority = abs(
                        utils_rl.adjust_signal(
                            abs(float(priority)),
                            new_neural_signal,
                            clf_probs=clf_probs,
                            beta=beta,
                        )
                    )

            agent.remember(state, action, reward, next_state, done, priority = priority, q_augmentation = q_augmentation)
            state = next_state
            # evaluate agent
            if combined_steps % eval_update == 0:
                if domain_key == "F": #flappy bird
                    eval_reward, eval_success = utils_rl.evaluate(env=FlappyBird(score_limit=100), agent=agent, episodes=25, steps=steps, domain_key=domain_key, random_seed=seed)
                else: #lunar lander
                    eval_reward, eval_success = utils_rl.evaluate(env=LunarLander(), agent=agent, episodes=25, steps=steps, domain_key=domain_key, random_seed=seed)
                
                # store success rate
                all_episode_success.append(eval_success)
                all_total_rewards.extend(eval_reward)
                all_episode_steps.append(combined_steps)
                score_avg = np.mean(all_total_rewards[-200:])

            combined_steps += 1

        # bar update
        pbar.set_postfix(
            {"Score": f"{score_avg:7.2f}",
                "Eval": f"{eval_success:.3f}",
            }, refresh=True
        )          
        pbar.update(1)
        

        # ONLINE POST-TRAINING LOOP
        for online_episode in range(0, online_episodes_per_participant):
            # set seed
            if domain_key == "F":
                state, _ = env.reset(seed=online_seed) #seed for flappy bird
            else:
                state = env.reset(seed=online_seed) #seed for lunar lander

            online_seed += 1 #increment seed

            # reset total reward and state action value
            total_reward = 0
            if use_online_state_dec:
                buffer.clear()
                ep_states, ep_times = [], []

            for online_step in range(steps):
                # choose action
                action, _ = agent.chooseAction(state, epsilon)
                
                # take action in env
                if domain_key == "F":
                    next_state, reward, done, terminated, _ = env.step(action) #flappy bird
                else:
                    terminated = False
                    next_state, reward, done, _ = env.step(action) #lunar lander

                    if online_step == steps-1:
                        reward -= 100

                q_augmentation = 0.0
                if use_online_state_dec:
                    neural_signal, clf_probs = utils_rl.classify_online_state_step(
                        clf,
                        state=state,
                        ep_state_history=ep_states,
                        ep_time_history=ep_times,
                        step_time_s=online_step * step_dt_s,
                        decoder_source=decoder_source,
                        window_duration_s=window_duration_s,
                        fnirs_rate_hz=fnirs_rate_hz,
                        buffer=buffer,
                    )
                    if gr == 2:
                        clf_probs = "regression"
                    new_neural_signal = buffer.get_neural_credit(
                        granularity=granularity, X=max(1, int(smoothing_window_size))
                    )
                    if noise > 0.0:
                        new_neural_signal = ml.noisy_output(
                            clf, new_neural_signal, granularity, flip_rate=noise
                        )
                    reward, priority, q_augmentation = utils_rl.neuro_augment_transition(
                        reward,
                        neural_signal=new_neural_signal,
                        clf_probs=clf_probs,
                        means=means,
                        beta=beta,
                        flags=flags,
                        agent=agent,
                        algorithm="DQN",
                        action=action,
                        state=state,
                        next_state=next_state,
                        done=done,
                        buffer_type=buffer_type,
                    )
                else:
                    priority = utils_rl.td_priority(agent, "DQN", reward, action, state, next_state, done=done, buffer_type=buffer_type)

                agent.remember(state=state, action=action, reward=reward, next_state=next_state, done=done, priority=priority, q_augmentation=q_augmentation)
                
                state = next_state
                total_reward += reward

                # evaluate agent
                if combined_steps % eval_update == 0:
                    if domain_key == "F": #flappy bird
                        eval_reward, eval_success = utils_rl.evaluate(env=FlappyBird(score_limit=100), agent=agent, episodes=25, steps=steps, domain_key=domain_key, random_seed=seed)
                    else: #lunar lander
                        eval_reward, eval_success = utils_rl.evaluate(env=LunarLander(), agent=agent, episodes=25, steps=steps, domain_key=domain_key, random_seed=seed)
                    
                    # store success rate
                    all_episode_success.append(eval_success)
                    all_total_rewards.extend(eval_reward)
                    all_episode_steps.append(combined_steps)
                    score_avg = np.mean(all_total_rewards[-200:])
            
                combined_steps += 1

                if done or terminated:                    
                    break

            if eval_success >= success_save_threshold and save_agent:
                # save agent if above success save threshold
                torch.save({
                    'episode': episode,
                    'model_state_dict': agent.policy_net.state_dict(),
                    'target_model_state_dict': agent.target_net.state_dict(),
                    'optimizer_state_dict': agent.optimizer.state_dict(),
                    'epsilon': epsilon,  
                }, f"{str(domain_key).upper()}Policy{str(int(eval_success*100))}")

            # bar update
            pbar.set_postfix(
                {"Score": f"{score_avg:7.2f}",
                    "Eval": f"{eval_success:.3f}",
                }, refresh=True
            )          
            pbar.update(1)
            combined_episodes += 1 

    post_training_episode_start = combined_episodes

    # ONLINE POST-TRAINING LOOP
    for online_episode in range(online_episodes_per_participant*total_participant_episodes, episodes_num):
        # set seed
        if domain_key == "F":
            state, _ = env.reset(seed=online_seed) #seed for flappy bird
        else:
            state = env.reset(seed=online_seed) #seed for lunar lander

        online_seed += 1 #increment seed

        # reset total reward and state action value
        total_reward = 0
        if use_online_state_dec:
            buffer.clear()
            ep_states, ep_times = [], []

        for online_step in range(steps):
            # choose action
            action, _ = agent.chooseAction(state, epsilon)
            
            # take action in env
            if domain_key == "F":
                next_state, reward, done, terminated, _ = env.step(action) #flappy bird
            else:
                terminated = False
                next_state, reward, done, _ = env.step(action) #lunar lander

                if  online_step == steps-1:
                    reward -= 100

            q_augmentation = 0.0
            if use_online_state_dec:
                neural_signal, clf_probs = utils_rl.classify_online_state_step(
                    clf,
                    state=state,
                    ep_state_history=ep_states,
                    ep_time_history=ep_times,
                    step_time_s=online_step * step_dt_s,
                    decoder_source=decoder_source,
                    window_duration_s=window_duration_s,
                    fnirs_rate_hz=fnirs_rate_hz,
                    buffer=buffer,
                )
                if gr == 2:
                    clf_probs = "regression"
                new_neural_signal = buffer.get_neural_credit(
                    granularity=granularity, X=max(1, int(smoothing_window_size))
                )
                if noise > 0.0:
                    new_neural_signal = ml.noisy_output(
                        clf, new_neural_signal, granularity, flip_rate=noise
                    )
                reward, priority, q_augmentation = utils_rl.neuro_augment_transition(
                    reward,
                    neural_signal=new_neural_signal,
                    clf_probs=clf_probs,
                    means=means,
                    beta=beta,
                    flags=flags,
                    agent=agent,
                    algorithm="DQN",
                    action=action,
                    state=state,
                    next_state=next_state,
                    done=done,
                    buffer_type=buffer_type,
                )
            else:
                priority = utils_rl.td_priority(agent, "DQN", reward, action, state, next_state, done=done, buffer_type=buffer_type)

            agent.remember(state=state, action=action, reward=reward, next_state=next_state, done=done, priority=priority, q_augmentation=q_augmentation)
            
            state = next_state
            total_reward += reward

            # evaluate agent
            if combined_steps % eval_update == 0:
                if domain_key == "F": #flappy bird
                    eval_reward, eval_success = utils_rl.evaluate(env=FlappyBird(score_limit=100), agent=agent, episodes=25, steps=steps, domain_key=domain_key, random_seed=seed)
                else: #lunar lander
                    eval_reward, eval_success = utils_rl.evaluate(env=LunarLander(), agent=agent, episodes=25, steps=steps, domain_key=domain_key, random_seed=seed)
                
                # store success rate
                all_episode_success.append(eval_success)
                all_total_rewards.extend(eval_reward)
                all_episode_steps.append(combined_steps)
                score_avg = np.mean(all_total_rewards[-200:])
        
            combined_steps += 1

            if done or terminated:                    
                break

        if eval_success >= success_save_threshold and save_agent:
            # save agent if above success save threshold
            torch.save({
                'episode': episode,
                'model_state_dict': agent.policy_net.state_dict(),
                'target_model_state_dict': agent.target_net.state_dict(),
                'optimizer_state_dict': agent.optimizer.state_dict(),
                'epsilon': epsilon,  
            }, f"{str(domain_key).upper()}Policy{str(int(eval_success*100))}")

        # bar update
        pbar.set_postfix(
            {"Score": f"{score_avg:7.2f}",
                "Eval": f"{eval_success:.3f}",
            }, refresh=True
        )          
        pbar.update(1)
        combined_episodes += 1 

    # close environment
    pbar.close()
    env.close()

    results = None
    offline_metrics = utils_rl.summarize_offline_decoder(
        ml, classes_truth, classes_pred, granularity, flags
    )

    if save_results:
        results = utils_rl.Results.save_results(
            experiment_list=flags,
            episodes=total_participant_episodes,
            total_rewards=all_total_rewards,
            success_rate=all_episode_success,
            steps=all_episode_steps,
            index_of_interest=post_training_episode_start,
            save_to_csv=save_to_csv,
            offline_metrics=offline_metrics,
            decoder_fit_reports=decoder_fit_reports,
            model_hyperparameters=model_hyperparameters,
        )

    print("Summation of participant episodes seen: ", total_participant_episodes)
    print("Elapsed time in hours: ", (time.time() - start_time) / 3600)

    return results


def train_robot(env:gymnasium.Env, 
          task_df:pd.DataFrame, 
          agent: DDPG, 
          clf, 
          processor: DatasetProcessor,
          ml: ModelTrainer,
          flags: list,
          fnirs_channel_names: List[str], 
          episodes_num: int, 
          steps: int, 
          window_duration_s: float, 
          granularity: str,
          means: tuple,
          fnirs_rate_hz: float = 5.2, 
          shift: float = 0.0, 
          noise = 0.0,
          smoothing_window_size: int = 0,
          eval_update: int = 200, 
          buffer_type: str = 'ER', 
          seed: int = 42,
          beta: float = 1.0,
          decoder_source: str = "fnirs",
          #epsilon
          save_results: bool = False, 
          save_to_csv: bool = False,
          verbose: bool = False,
          finetune_threshold = 0.0,
          success_save_threshold = 1.0,
          interleaving_n = 10,
          save_agent = False,
          decoder_fit_reports=None,
          model_hyperparameters=None,
    ):
    """
    Offline neuro + online Fetch (DDPG + HER) with the same experiment_list flags as ``train``
    """

    set_global_seed(seed)

    blank_episode_dict = {
            "state": [],
            "action": [],
            "reward": [],
            "next_state": [],
            "achieved_goal": [],
            "next_achieved_goal": [],
            "desired_goal": [],
            "q_augmentation": [],
            "transition_priority": [],
            "done": [],
        }

    start_time = time.time()
    robot_df = task_df[task_df["desired_goal"].notna()].copy()
    
    # calculate window size + initialize buffer
    sample_period_s = 1.0 / fnirs_rate_hz
    buffer = fNIRSBuffer(window_duration_s=window_duration_s, sample_period_s=sample_period_s)
    use_online_state_dec = (0 not in flags) and utils_rl.is_state_decoder_source(decoder_source)
    step_dt_s = utils_rl.estimate_task_step_dt_s(robot_df, default_dt_s=0.106)
    grouped = robot_df.groupby(["participantKey", "episode"])

    # Calculate total number of participant episodes
    total_participant_episodes = robot_df.drop_duplicates(subset=["participantKey", "episode"]).shape[0]
    print("Total Participant Episodes: ", total_participant_episodes, "Flags: ", flags)

    # check if robot dataframe is empty
    # if robot_df.empty:
        # rw_df = task_df[task_df["participantKey"].astype(str).str.contains("RW", na=False)].copy()
    if robot_df.empty:
        raise ValueError("No robot rows in task_df (need desired_goal or RW in participantKey).")

    # granularity index
    if granularity[0] == "b": gr = 0
    if granularity[0] == "t": gr = 1
    if granularity[0] == "c": gr = 2


    # rewards, timesteps, success rate, optimality predictions
    all_total_rewards, all_episode_steps, all_episode_success, classes_pred, classes_truth = [],[],[],[],[]
    eval_success, combined_steps, combined_episodes = (0.0, 0, 0)

    # training progress bar
    bar_format = '{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed} < {remaining}, {rate_fmt} | {postfix}]'
    pbar = trange(episodes_num, unit="ep", bar_format=bar_format, ascii=True)
    
    last_seed, score_avg = 0, 0.0
    online_seed = begin_rl_training(seed)    
    minibatch = []

    # OFFLINE DATASET TRAINING LOOP
    for (participant, episode), episode_df in grouped:
        total_reward = 0.0
        done = False

        # get episode data
        buffer.clear()  # smoothing must not carry classifications across episodes
        episode_dict = dc(blank_episode_dict)
        rows = episode_df.reset_index(drop=True)
        n = len(rows)

        # get seed
        offline_seed = int(rows["seed"].iloc[0])

        # reset environment
        state_dict, _ = env.reset(seed=offline_seed)
        state = state_dict["observation"]
        achieved_goal = state_dict["achieved_goal"]
        desired_goal = state_dict["desired_goal"]

        # OFFLINE DATASET PRE-TRAINING LOOP
        for offline_step in range(1, n):
            state = state_dict["observation"]
            achieved_goal = state_dict["achieved_goal"]
            desired_goal = state_dict["desired_goal"]

            action = vectorize_action(rows["actions"].iloc[offline_step])
            action_dist = rows["optimal_actions"].iloc[offline_step]
            reward_dataset = rows["rewards"].iloc[offline_step]
            state_dataset = rows["states"].iloc[offline_step]
            final_step = rows["steps"].iloc[offline_step]

            # initialize q augmentation
            q_augmentation = 0.0

            # if action is Nan, skip
            if action.size == 0 or not np.isfinite(action).all():
                continue

            next_state_dict, reward, done, terminated, info = env.step(action)
            next_state = next_state_dict["observation"]
            next_achieved_goal = next_state_dict["achieved_goal"]
            next_desired_goal = next_state_dict["desired_goal"]

            # get next state unless episode ends
            if offline_step + 1 < n:
                next_state_dataset = rows["states"].iloc[offline_step + 1]
                next_action_dist = rows["optimal_actions"].iloc[offline_step + 1]
            else:
                next_state_dataset = rows["states"].iloc[offline_step]
                next_action_dist = action_dist

            priority = utils_rl.td_priority(agent, "DDPG", float(reward), action, state, next_state, goal=desired_goal, buffer_type=buffer_type)

            if 0 not in flags:
                rl_timestamp = rows["time"].iloc[offline_step]
                neural_signal, clf_probs, class_truth, scoreable = utils_rl.classify_neural_at_time(
                    clf,
                    decoder_source=decoder_source,
                    rows=rows,
                    step_idx=offline_step,
                    processor=processor,
                    timestamp=rl_timestamp,
                    participant=participant,
                    window_duration_s=window_duration_s,
                    fnirs_rate_hz=fnirs_rate_hz,
                    fnirs_channels=fnirs_channel_names,
                    granularity=granularity,
                    buffer=buffer,
                    shift=shift,
                )

                if gr == 2:
                    clf_probs = "regression"

                new_neural_signal = buffer.get_neural_credit(granularity=granularity, X=smoothing_window_size)

                if noise > 0.0:
                    new_neural_signal = ml.noisy_output(clf, new_neural_signal, granularity, flip_rate=noise)

                if verbose and (1 in flags or 2 in flags or 3 in flags):
                    print(
                        f"Neuro aug flags={flags} ep={episode} pid={participant} "
                        f"signal={new_neural_signal} reward={reward}"
                    )
                reward, priority, q_augmentation = utils_rl.neuro_augment_transition(
                    float(reward),
                    neural_signal=new_neural_signal,
                    clf_probs=clf_probs,
                    means=means,
                    beta=beta,
                    flags=flags,
                    agent=agent,
                    algorithm="DDPG",
                    action=action,
                    state=state,
                    next_state=next_state,
                    goal=desired_goal,
                    buffer_type=buffer_type,
                )

                if scoreable and class_truth is not None:
                    if smoothing_window_size > 1 or noise > 0.0:
                        classes_pred.append(new_neural_signal)
                    else:
                        classes_pred.append(neural_signal)
                    classes_truth.append(class_truth)

            episode_dict["state"].append(state)
            episode_dict["action"].append(action.astype(np.float32))
            episode_dict["reward"].append(reward)
            episode_dict["next_state"].append(next_state.astype(np.float32))
            episode_dict["achieved_goal"].append(achieved_goal.astype(np.float32))
            episode_dict["next_achieved_goal"].append(next_achieved_goal.astype(np.float32))
            episode_dict["desired_goal"].append(desired_goal.astype(np.float32))
            episode_dict["transition_priority"].append(priority)
            episode_dict["q_augmentation"].append(float(q_augmentation))
            episode_dict["done"].append(float(done))

            if combined_steps % eval_update == 0:
                # print(steps, seed)
                eval_success, eval_reward = utils_rl.evaluate_fetch(utils.make_fetch_env(), agent, steps=steps, episodes=25, random_seed=seed)
                all_episode_success.append(eval_success)
                all_total_rewards.extend(eval_reward)
                all_episode_steps.append(combined_steps)
                score_avg = np.mean(all_total_rewards[-200:])

                if eval_success >= success_save_threshold:
                    agent.save_weights()
                    torch.save(
                        {
                            "episode": episode,
                            "actor": agent.actor.state_dict(),
                            "critic": agent.critic.state_dict(),
                            "actor_target": agent.actor_target.state_dict(),
                            "critic_target": agent.critic_target.state_dict(),
                            "actor_optim": agent.actor_optim.state_dict(),
                            "critic_optim": agent.critic_optim.state_dict(),
                        },
                        "FetchPolicy" + str(int(eval_success * 100)) + ".pth",
                    )
            state_dict = next_state_dict
            combined_steps += 1
        
        minibatch.append(dc(episode_dict))

        if len(minibatch) == 20:
            agent.store(minibatch)
            for _ in range(10):
                actor_loss, critic_loss = agent.train()
            
            agent.update_networks()
            minibatch = []

        # bar update
        pbar.set_postfix(
            {"Score": f"{score_avg:7.2f}",
                "Eval": f"{eval_success:.3f}",
            }, refresh=True
        )    

        pbar.update(1)

        # ONLINE MID-TRAINING LOOP
        for online_episode in range(0, interleaving_n):

            state_dict, _ = env.reset(seed=online_seed)

            online_seed += 1
            total_reward = 0.0

            online_ep = dc(blank_episode_dict)

            for online_step in range(steps):
                state = state_dict["observation"].astype(np.float32).ravel()
                desired_goal = state_dict["desired_goal"].astype(np.float32).ravel()
                achieved_goal = state_dict["achieved_goal"].astype(np.float32).ravel()

                action = agent.choose_action(state, desired_goal, train_mode=True)
                next_state_dict, reward, terminated, truncated, info = env.step(action)
                
                done = float(terminated or truncated)
                next_state = next_state_dict["observation"].astype(np.float32).ravel()
                next_achieved_goal = next_state_dict["achieved_goal"].astype(np.float32).ravel()

                priority = utils_rl.td_priority(agent, "DDPG", float(reward), action, state, next_state, goal=desired_goal, buffer_type=buffer_type)

                online_ep["state"].append(state)
                online_ep["action"].append(action.astype(np.float32))
                online_ep["reward"].append(float(reward))
                online_ep["next_state"].append(next_state)
                online_ep["achieved_goal"].append(achieved_goal)
                online_ep["next_achieved_goal"].append(next_achieved_goal)
                online_ep["desired_goal"].append(desired_goal)
                online_ep["done"].append(done)
                online_ep["q_augmentation"].append(float(0.0))
                online_ep["transition_priority"].append(priority)

                total_reward += float(reward)

                if combined_steps % eval_update == 0:
                    eval_success, eval_reward = utils_rl.evaluate_fetch(utils.make_fetch_env(), agent, steps=steps, episodes=25, random_seed=seed)
                    
                    # store success rate
                    all_episode_success.append(eval_success)
                    all_total_rewards.extend(eval_reward)
                    all_episode_steps.append(combined_steps)
                    score_avg = np.mean(all_total_rewards[-200:])
                
                state_dict = next_state_dict
                combined_steps += 1

                if terminated or truncated:
                    break

            if eval_success >= success_save_threshold and save_agent:
                agent.save_weights()
                torch.save(
                    {
                        "episode": episode,
                        "actor": agent.actor.state_dict(),
                        "critic": agent.critic.state_dict(),
                        "actor_target": agent.actor_target.state_dict(),
                        "critic_target": agent.critic_target.state_dict(),
                        "actor_optim": agent.actor_optim.state_dict(),
                        "critic_optim": agent.critic_optim.state_dict(),
                    },
                    "FetchPolicy" + str(int(eval_success * 100)) + ".pth",
                )

            if use_online_state_dec:
                total_reward = utils_rl.augment_online_robot_episode(
                    online_ep,
                    clf=clf,
                    ml=ml,
                    agent=agent,
                    flags=flags,
                    means=means,
                    beta=beta,
                    granularity=granularity,
                    buffer=buffer,
                    smoothing_window_size=smoothing_window_size,
                    noise=noise,
                    buffer_type=buffer_type,
                    decoder_source=decoder_source,
                    window_duration_s=window_duration_s,
                    fnirs_rate_hz=fnirs_rate_hz,
                    step_dt_s=step_dt_s,
                )

            minibatch.append(dc(online_ep))

            if len(minibatch) == 20:
                agent.store(minibatch)
                
                for _ in range(10): actor_loss, critic_loss = agent.train()

                agent.update_networks()
                minibatch = []

            # bar update
            pbar.set_postfix(
                {"Score": f"{score_avg:7.2f}",
                    "Eval": f"{eval_success:.3f}",
                }, refresh=True
            )    

            pbar.update(1)
            combined_episodes += 1

    index_of_interest = combined_episodes

    # ONLINE POST-TRAINING LOOP
    for online_episode in range(total_participant_episodes*interleaving_n, episodes_num):
        state_dict, _ = env.reset(seed=online_seed)

        online_seed += 1
        total_reward = 0.0

        online_ep = dc(blank_episode_dict)

        for online_step in range(steps):
            state = state_dict["observation"].astype(np.float32).ravel()
            desired_goal = state_dict["desired_goal"].astype(np.float32).ravel()
            achieved_goal = state_dict["achieved_goal"].astype(np.float32).ravel()

            action = agent.choose_action(state, desired_goal, train_mode=True)
            next_state_dict, reward, terminated, truncated, info = env.step(action)
            
            done = float(terminated or truncated)
            next_state = next_state_dict["observation"].astype(np.float32).ravel()
            next_achieved_goal = next_state_dict["achieved_goal"].astype(np.float32).ravel()

            priority = utils_rl.td_priority(agent, "DDPG", float(reward), action, state, next_state, goal=desired_goal, buffer_type=buffer_type)

            online_ep["state"].append(state)
            online_ep["action"].append(action.astype(np.float32))
            online_ep["reward"].append(float(reward))
            online_ep["next_state"].append(next_state)
            online_ep["achieved_goal"].append(achieved_goal)
            online_ep["next_achieved_goal"].append(next_achieved_goal)
            online_ep["desired_goal"].append(desired_goal)
            online_ep["done"].append(done)
            online_ep["q_augmentation"].append(float(0.0))
            online_ep["transition_priority"].append(priority)

            total_reward += float(reward)

            if combined_steps % eval_update == 0:
                eval_success, eval_reward = utils_rl.evaluate_fetch(utils.make_fetch_env(), agent, steps=steps, episodes=25, random_seed=seed)
                
                # store success rate
                all_episode_success.append(eval_success)
                all_total_rewards.extend(eval_reward)
                all_episode_steps.append(combined_steps)
                score_avg = np.mean(all_total_rewards[-200:])
            
            state_dict = next_state_dict
            combined_steps += 1

            if terminated or truncated:
                break

        if eval_success >= success_save_threshold and save_agent:
            agent.save_weights()
            torch.save(
                {
                    "episode": episode,
                    "actor": agent.actor.state_dict(),
                    "critic": agent.critic.state_dict(),
                    "actor_target": agent.actor_target.state_dict(),
                    "critic_target": agent.critic_target.state_dict(),
                    "actor_optim": agent.actor_optim.state_dict(),
                    "critic_optim": agent.critic_optim.state_dict(),
                },
                "FetchPolicy" + str(int(eval_success * 100)) + ".pth",
            )

        if use_online_state_dec:
            total_reward = utils_rl.augment_online_robot_episode(
                online_ep,
                clf=clf,
                ml=ml,
                agent=agent,
                flags=flags,
                means=means,
                beta=beta,
                granularity=granularity,
                buffer=buffer,
                smoothing_window_size=smoothing_window_size,
                noise=noise,
                buffer_type=buffer_type,
                decoder_source=decoder_source,
                window_duration_s=window_duration_s,
                fnirs_rate_hz=fnirs_rate_hz,
                step_dt_s=step_dt_s,
            )

        minibatch.append(dc(online_ep))

        if len(minibatch) == 20:
            agent.store(minibatch)
            
            for _ in range(10): actor_loss, critic_loss = agent.train()

            agent.update_networks()
            minibatch = []

        # bar update
        pbar.set_postfix(
            {"Score": f"{score_avg:7.2f}",
                "Eval": f"{eval_success:.3f}",
            }, refresh=True
        )    

        pbar.update(1)
        combined_episodes += 1
 
    env.close()

    offline_metrics = utils_rl.summarize_offline_decoder(
        ml, classes_truth, classes_pred, granularity, flags
    )

    results = None
    if save_results:
        results = utils_rl.Results.save_results(
            experiment_list=flags,
            episodes=total_participant_episodes,
            total_rewards=all_total_rewards,
            success_rate=all_episode_success,
            steps=all_episode_steps,
            index_of_interest=index_of_interest,
            save_to_csv=save_to_csv,
            offline_metrics=offline_metrics,
            decoder_fit_reports=decoder_fit_reports,
            model_hyperparameters=model_hyperparameters,
        )

    print(f"Robot episode {online_episode}, Reward: {total_reward:.2f}, Success: {eval_success:.2f}")
    print("Summation of participant episodes seen: ", total_participant_episodes)
    print("Elapsed time in hours: ", (time.time() - start_time) / 3600)

    return results


def vectorize_action(x, dtype=np.float32):
    return np.asarray(x, dtype=dtype).ravel()
