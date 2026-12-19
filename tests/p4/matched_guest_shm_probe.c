#include <fcntl.h>
#include <stdio.h>
#include <sys/mman.h>
#include <sys/wait.h>
#include <unistd.h>

int main(int argc, char **argv)
{
    char name[64];
    if (argc == 2) {
        int fd = shm_open(argv[1], O_RDWR, 0);
        if (fd < 0)
            return 1;
        char *data = mmap(NULL, 4096, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
        close(fd);
        if (data == MAP_FAILED || data[0] != 'P')
            return 1;
        data[0] = '4';
        return 0;
    }

    snprintf(name, sizeof(name), "/p4-preflight-%ld", (long)getpid());
    int fd = shm_open(name, O_CREAT | O_EXCL | O_RDWR, 0600);
    if (fd < 0) {
        perror("shm_open");
        return 1;
    }
    if (ftruncate(fd, 4096) != 0) {
        perror("ftruncate");
        shm_unlink(name);
        return 1;
    }
    char *data = mmap(NULL, 4096, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    close(fd);
    if (data == MAP_FAILED) {
        perror("mmap");
        shm_unlink(name);
        return 1;
    }
    data[0] = 'P';
    pid_t child = fork();
    if (child == 0) {
        execl("/proc/self/exe", argv[0], name, (char *)NULL);
        perror("execl");
        _exit(1);
    }
    int status;
    int ok = child > 0 && waitpid(child, &status, 0) == child &&
             WIFEXITED(status) && WEXITSTATUS(status) == 0 && data[0] == '4';
    munmap(data, 4096);
    shm_unlink(name);
    if (!ok)
        return 1;
    puts("P4_POSIX_SHM_REEXEC_PASS");
    return 0;
}
