class GlobalVars:
    """
    A Singleton class that holds global variables.

    Attributes
    ----------
    _instance : GlobalVars, optional
        The unique instance of the GlobalVars class, default is None.
    timepoint : int
        The current timepoint of the simulation.

    Examples
    --------
    >>> global_vars = GlobalVars()
    >>> global_vars.timepoint
    0
    >>> global_vars.timepoint = 5
    >>> global_vars2 = GlobalVars()
    >>> global_vars2.timepoint
    5
    """

    _instance = None

    def __new__(cls):
        """
        Create a new instance of the GlobalVars class if it does not exist, or return the existing one.

        Returns
        -------
        GlobalVars
            The unique instance of the GlobalVars class.
        """
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            # Initialize the global variable 'timepoint'
            cls._instance.timepoint = 0
            cls._instance.cell = 0
        return cls._instance
