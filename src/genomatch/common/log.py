import logging


def setup_logger():
    """
    Sets up a logger with distinct formatting and filtering for INFO, WARNING, and ERROR levels.
    This function configures a highly visible and differentiated logging system to facilitate
    easy monitoring and debugging of an application's behavior.

    Returns:
        logger (Logger): A configured logger instance with customized output formatting and level-specific handlers.
    """

    # Create a logger named 'MyLogger' and set its minimum catch level to DEBUG
    logger = logging.getLogger('MyLogger')
    logger.setLevel(logging.DEBUG)

    # Formatters define the log message format and date format for each log level
    formatter_info = logging.Formatter(
        '%(asctime)s - INFO - %(message)s', datefmt='%Y-%m-%d %H:%M:%S')
    formatter_warning = logging.Formatter(
        '%(asctime)s - WARNING - \033[93m%(message)s\033[0m', datefmt='%Y-%m-%d %H:%M:%S')
    formatter_error = logging.Formatter(
        '%(asctime)s - ERROR - \033[91m%(message)s\033[0m', datefmt='%Y-%m-%d %H:%M:%S')

    # Handlers are responsible for dispatching the appropriate log messages to the logger's output
    # StreamHandler outputs logs to the console, and each handler is set up for a specific log level
    handler_info = logging.StreamHandler()
    handler_info.setLevel(logging.INFO)
    handler_info.setFormatter(formatter_info)
    handler_info.addFilter(lambda record: record.levelno == logging.INFO)  # Filter to pass only INFO logs

    handler_warning = logging.StreamHandler()
    handler_warning.setLevel(logging.WARNING)
    handler_warning.setFormatter(formatter_warning)
    handler_warning.addFilter(lambda record: record.levelno == logging.WARNING)  # Filter to pass only WARNING logs

    handler_error = logging.StreamHandler()
    handler_error.setLevel(logging.ERROR)
    handler_error.setFormatter(formatter_error)
    handler_error.addFilter(lambda record: record.levelno == logging.ERROR)  # Filter to pass only ERROR logs

    # Add the handlers to the logger to activate them
    logger.addHandler(handler_info)
    logger.addHandler(handler_warning)
    logger.addHandler(handler_error)

    return logger
