import os
import torch
from datetime import datetime

from utils.train_eval import train_one_epoch, val_one_epoch, get_model, get_optimizer, get_criterion, create_lr_scheduler
from datasets.common import get_dataloader


def main(args):
    data_loader_train = get_dataloader(args.data_name, args.train_option, args.train_b, args.train_nw)
    data_loader_val = get_dataloader(args.data_name, args.val_option, args.val_b, args.val_nw)

    model = get_model(args.model_name, pretrain=args.resume, path=args.weight_path)

    optimizer = get_optimizer(args.optimizer_name, [p for p in model.parameters() if p.requires_grad], args.lr, weight_decay=args.weight_decay, momentum=args.momentum)

    scaler = torch.cuda.amp.GradScaler() if args.amp else None

    device = args.device if torch.cuda.is_available() else 'cpu' # 需要改，返回的 True 表示至少有一个 GPU 可用
    criterion = get_criterion('CE', device, weight=args.loss_weight)

    if args.warm_up:
        print('warm_up')
        scheduler = create_lr_scheduler(optimizer, len(data_loader_train), args.epochs, warmup=True, warmup_epochs=args.warm_epochs)
    elif args.scheduler_name is None:
        scheduler = None
    # else:
    #     # scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer, milestones=[70,180,250], gamma=0.5)
    #     pass

    model.to(device)
    min_val_mean_loss = args.min_val_mean_loss 
    now = datetime.now()
    work_dir = os.path.join('./work_dir', args.work_dir)
    if not os.path.exists(work_dir):
        os.mkdir(work_dir)
    formatted_now = now.strftime("%Y-%m-%d-%H-%M")
    work_dir = os.path.join('./work_dir', args.work_dir, formatted_now)
    if not os.path.exists(work_dir):
        os.mkdir(work_dir)
        os.mkdir(os.path.join(work_dir, 'weights'))
    for epoch in range(args.start_epoch, args.epochs):
        train_mean_loss = train_one_epoch(model, criterion, optimizer, scheduler, data_loader_train, device, epoch, scaler)
        val_mean_loss,val_info = val_one_epoch(model, criterion, data_loader_val, device, epoch)
        current_lr = round(optimizer.param_groups[0]['lr'], 9)

        with open(os.path.join(work_dir,'train-{}-{}-{}-{}-{}.txt'.format(args.model_name, args.data_name, args.optimizer_name, args.lr, args.scheduler_name)),mode='a') as file:
            file.write('epoch:{}, lr:{}, train mean loss:{}, val mean loss:{}\n'.format(epoch, current_lr, round(train_mean_loss.item(), 3), round(val_mean_loss.item(), 3)))
        with open(os.path.join(work_dir,'val-{}-{}-{}-{}-{}.txt'.format(args.model_name, args.data_name, args.optimizer_name, args.lr, args.scheduler_name)),mode='a') as file:
            file.write('epoch:{}, lr:{}, acc:{}, precision:{}, iou:{}, f1_score:{}, kappa:{}, val mean loss:{}\n'.format(epoch, current_lr, val_info['acc'], val_info['precision'], val_info['iou'], val_info['f1_score'], val_info['kappa'], round(val_mean_loss.item(), 3)))
            
        if val_mean_loss<min_val_mean_loss:
            min_val_mean_loss = val_mean_loss
            torch.save(model.state_dict(), os.path.join(work_dir, 'weights', 'best.pth'))
        if epoch%20 == 0:
            torch.save(model.state_dict(), os.path.join(work_dir, 'weights', 'epoch-{}.pth'.format(epoch)))

def parse_args():
    import argparse
    parser = argparse.ArgumentParser(description="change detection model training")

    parser.add_argument("--device", default='cuda', help="training device")
    parser.add_argument("--num_classes", default=2, type=int)
    parser.add_argument("--epochs", default=200, type=int, metavar="N", help="number of total epochs to train")
    parser.add_argument("--train_b", default=1, type=int, help="train batch size")
    parser.add_argument("--val_b", default=1, type=int, help="val batch size")
    parser.add_argument("--train_nw", default=0, type=int, help="train num of workers")
    parser.add_argument("--val_nw", default=0, type=int, help="val num of workers")
    parser.add_argument("--data_name", default=None, help="val batch size")
    parser.add_argument("--model_name", default=None, help="num of workers")
    parser.add_argument("--train_option", default=None)
    parser.add_argument("--val_option", default=None)
    
    parser.add_argument("--optimizer_name", default=None, help="val batch size")
    parser.add_argument("--warm_up", default=False)
    parser.add_argument("--warm_epochs", type=int, default=10)
    parser.add_argument("--scheduler_name", default=None)
    parser.add_argument('--lr', default=1e-3, type=float, help='initial learning rate')
    parser.add_argument('--weight_decay', default=0.0, type=float)
    parser.add_argument('--momentum', default=0.9, type=float)

    parser.add_argument("--loss_weight", default=None)
    parser.add_argument("--work_dir", default=None)
    parser.add_argument("--is_frozen", default=False)

    parser.add_argument("--amp", default=False, type=bool)
    parser.add_argument("--resume", default=False, type=bool)
    parser.add_argument("--weight_path", default=None)
    parser.add_argument('--start_epoch', default=0, type=int, metavar='N')
    parser.add_argument('--min_val_mean_loss', default=9999., type=float, metavar='N')

    return parser.parse_args()

if __name__ == '__main__':
    args = parse_args()
    main(args)

