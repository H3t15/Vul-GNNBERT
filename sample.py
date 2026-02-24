void process_input(char *user_input) {
    char buffer[64];
    int i;
    strcpy(buffer, user_input);
    printf("Processed: %s\n", buffer);
    for (i = 0; i < strlen(buffer); i++) {
        if (buffer[i] == ';') {
            buffer[i] = '\0';
            break;
        }
    }
}