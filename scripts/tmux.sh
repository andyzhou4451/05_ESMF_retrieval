#!/bin/bash
# tmux 使用速查。这个文件原来是纯笔记但扩展名为 .sh，bash -n 会报错；现在改成可执行帮助脚本。
cat <<'EOF'
创建新会话:        tmux new -s <name>
分离当前会话:      Ctrl+b d  或  tmux detach
列出会话:          tmux ls
重新连接会话:      tmux attach -t <name>
终止指定会话:      tmux kill-session -t <name>
选择会话:          Ctrl+b s
重命名当前会话:    Ctrl+b $
左右分割窗格:      Ctrl+b %
上下分割窗格:      Ctrl+b "
移动窗格焦点:      Ctrl+b <方向键>
关闭当前窗格:      Ctrl+b x
EOF
