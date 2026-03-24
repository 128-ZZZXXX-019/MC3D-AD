import sys
import argparse
import logging
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import pprint
import shutil
import time
import warnings
import torch
import torch.optim
import yaml
from datasets.data_builder import build_dataloader
from easydict import EasyDict
from models.model_helper import ModelHelper
from tensorboardX import SummaryWriter
from utils.criterion_helper import build_criterion
from utils.lr_helper import get_scheduler
from utils.misc_helper import (
    AverageMeter,
    create_logger,
    get_current_time,
    load_state,
    save_checkpoint,
    set_random_seed,
)
from utils.optimizer_helper import get_optimizer
from utils.vis_helper import visualize_compound
from utils.eval_helper import dump, log_metrics, merge_together, performances

warnings.filterwarnings("ignore")

parser = argparse.ArgumentParser(description="MC3D-AD Framework")
parser.add_argument("--config", default="./config.yaml")
parser.add_argument("-e", "--evaluate", action="store_true")


def main():
    global args, config, key_metric, best_metric
    args = parser.parse_args()

    with open(args.config) as f:
        config = EasyDict(yaml.load(f, Loader=yaml.FullLoader))

    # 自动选择 GPU
    if torch.cuda.is_available():
        gpu_count = torch.cuda.device_count()
        device = torch.device("cuda")
        print(f"🟢 检测到 {gpu_count} 块 GPU")
        if gpu_count > 1:
            print("✅ 启用 DataParallel 多卡训练")
    else:
        device = torch.device("cpu")
        print("⚠️ 没有检测到GPU，将使用CPU运行（速度较慢）")

    # 创建保存路径
    config.exp_path = os.path.dirname(args.config)
    config.save_path = os.path.join(config.exp_path, config.saver.save_dir)
    config.log_path = os.path.join(config.exp_path, config.saver.log_dir)
    config.evaluator.eval_dir = os.path.join(config.exp_path, config.evaluator.save_dir)
    os.makedirs(config.save_path, exist_ok=True)
    os.makedirs(config.log_path, exist_ok=True)

    current_time = get_current_time()
    tb_logger = SummaryWriter(config.log_path + "/events_dec/" + current_time)
    logger = create_logger("global_logger", config.log_path + f"/dec_{current_time}.log")
    logger.info("args: {}".format(pprint.pformat(args)))
    logger.info("config: {}".format(pprint.pformat(config)))

    # 设置随机种子
    random_seed = config.get("random_seed", None)
    reproduce = config.get("reproduce", None)
    if random_seed:
        set_random_seed(random_seed, reproduce)

    # 创建模型
    model = ModelHelper(config.net)
    model = model.to(device)
    model.device = device
    if torch.cuda.device_count() > 1:
        model = torch.nn.DataParallel(model)
        model.device = device

    # 选择活跃层
    layers = [module["name"] for module in config.net]
    frozen_layers = config.get("frozen_layers", [])
    active_layers = list(set(layers) ^ set(frozen_layers))
    logger.info(f"Layers: {layers}")
    logger.info(f"Active layers: {active_layers}")

    # 优化器、调度器
    parameters = [{"params": getattr(model.module if hasattr(model, 'module') else model, layer).parameters()} for layer in active_layers]
    optimizer = get_optimizer(parameters, config.trainer.optimizer)
    lr_scheduler = get_scheduler(optimizer, config.trainer.lr_scheduler)

    key_metric = config.evaluator["key_metric"]
    best_metric = -float("inf")

    last_epoch = 0

    auto_resume = config.saver.get("auto_resume", True)
    load_path = config.saver.get("load_path", None)
    # 🟢 新增：自动加载最近保存的模型
    if auto_resume:
        latest_ckpt = os.path.join(config.save_path, "ckpt.pth.tar")
        if os.path.exists(latest_ckpt):
            logger.info(f"=> Auto resume from {latest_ckpt}")
            best_metric, last_epoch = load_state(
                latest_ckpt,
                model,
                optimizer
            )
            logger.info(f"=> Resume done: epoch={last_epoch}, best_metric={best_metric}")

    # 数据加载
    train_loader, val_loader = build_dataloader(config.dataset, distributed=False)
    criterion = build_criterion(config.criterion)
    scaler = torch.cuda.amp.GradScaler()  # 混合精度

    if args.evaluate:
        validate(val_loader, model)
        return
    # 训练循环
    for epoch in range(last_epoch, config.trainer.max_epoch):
        last_iter = epoch * len(train_loader)
        train_one_epoch(train_loader, model, optimizer, lr_scheduler, epoch, last_iter, tb_logger, criterion, frozen_layers, scaler, device)
        lr_scheduler.step(epoch)

        # 定期验证
        if (epoch + 1) % config.trainer.val_freq_epoch == 0:
            ret_metrics=validate(val_loader, model)
            current_metric = ret_metrics[key_metric]

            is_best = current_metric > best_metric
            if is_best:
                best_metric = current_metric

            save_checkpoint(
                state={
                    "epoch": epoch + 1,
                    "state_dict": model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "best_metric": best_metric,
                },
                is_best=is_best,
                config=config
            )

            logger.info(
                f"Epoch [{epoch + 1}] {key_metric}: {current_metric:.6f}, "
                f"best: {best_metric:.6f}"
            )


def train_one_epoch(train_loader, model, optimizer, lr_scheduler, epoch, start_iter, tb_logger, criterion, frozen_layers, scaler, device):
    batch_time = AverageMeter(config.trainer.print_freq_step)
    data_time = AverageMeter(config.trainer.print_freq_step)
    losses = AverageMeter(config.trainer.print_freq_step)
    model.train()

    for layer in frozen_layers:
        module = getattr(model.module if hasattr(model, 'module') else model, layer)
        module.eval()
        for param in module.parameters():
            param.requires_grad = False

    logger = logging.getLogger("global_logger")
    end = time.time()

    for i, input in enumerate(train_loader):
        curr_step = start_iter + i
        current_lr = lr_scheduler.get_lr()[0]
        data_time.update(time.time() - end)

        input = {k: v.to(device) if torch.is_tensor(v) else v for k, v in input.items()}

        optimizer.zero_grad()
        with torch.cuda.amp.autocast():
            outputs = model(input)
            loss = sum([c.weight * c(outputs) for n, c in criterion.items()])

        scaler.scale(loss).backward()
        if config.trainer.get("clip_max_norm", None):
            torch.nn.utils.clip_grad_norm_(model.parameters(), config.trainer.clip_max_norm)
        scaler.step(optimizer)
        scaler.update()

        torch.cuda.empty_cache()
        losses.update(loss.item())
        batch_time.update(time.time() - end)

        if (curr_step + 1) % config.trainer.print_freq_step == 0:
            tb_logger.add_scalar("loss_train", losses.avg, curr_step + 1)
            tb_logger.add_scalar("lr", current_lr, curr_step + 1)
            tb_logger.flush()
            logger.info(f"Epoch [{epoch + 1}/{config.trainer.max_epoch}] Iter [{curr_step + 1}/{len(train_loader)}] "
                        f"Loss {losses.val:.5f} ({losses.avg:.5f}) LR {current_lr:.6f}")
        end = time.time()


def validate(val_loader, model):
    batch_time = AverageMeter(0)
    losses = AverageMeter(0)
    model.eval()
    rank = 0
    logger = logging.getLogger("global_logger")
    criterion = build_criterion(config.criterion)
    end = time.time()

    if rank == 0:
        os.makedirs(config.evaluator.eval_dir, exist_ok=True)

    with torch.no_grad():
        for i, input in enumerate(val_loader):
            outputs = model(input)
            dump(config.evaluator.eval_dir, outputs)
            loss = sum([c.weight * c(outputs) for n, c in criterion.items()])
            num = len(outputs["filename"])
            losses.update(loss.item(), num)
            batch_time.update(time.time() - end)
            end = time.time()

            if (i + 1) % config.trainer.print_freq_step == 0 and rank == 0:
                logger.info(f"Test: [{i + 1}/{len(val_loader)}]\tTime {batch_time.val:.3f} ({batch_time.avg:.3f})")

    ret_metrics = {}
    if rank == 0:
        logger.info("Gathering final results ...")
        logger.info(f" * Loss {losses.avg:.5f}\ttotal_num={losses.count}")
        fileinfos, labels, image_max_score, masks, pred, cls_label, cls_pred, points = merge_together(config.evaluator.eval_dir)
        shutil.rmtree(config.evaluator.eval_dir)
        ret_metrics = performances(fileinfos, labels, image_max_score, masks, pred, cls_label, cls_pred)
        log_metrics(ret_metrics, config.evaluator.metrics)
        if args.evaluate and config.evaluator.get("vis_compound", None):
            visualize_compound(fileinfos, pred, masks, labels, points, config.evaluator.vis_compound)

    model.train()
    return ret_metrics


if __name__ == "__main__":
    main()
